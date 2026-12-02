"""Stage 1 on the source island: discovery (NSGA-II-HDBSCAN), audit, distillation
into the compact MLP, and the tabular rivals on the same spatial partitions.

  python src/run_stage1.py --scene data/san_cristobal_landsat30.tif --out results/stage1_sc

Every number the script reports is written to <out>/metrics.json together with
the SHA-256 of the input scene and of the code files that produced it.
"""
import argparse
import hashlib
import json
import pathlib
import platform
import sys
import time

import hdbscan
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from galapagos_fewshot import BANDS, CLASSES, __version__  # noqa: E402
from galapagos_fewshot import baselines, data, discovery, mapping, metrics, split  # noqa: E402
from galapagos_fewshot import patches  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes():
    root = pathlib.Path(__file__).resolve().parent
    files = [pathlib.Path(__file__).resolve()] + sorted((root / "galapagos_fewshot").glob("*.py"))
    return {str(f.relative_to(root)): sha256(f) for f in files}


def _version(pkg):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "unknown"


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="GeoTIFF exported by src/gee/export_islas.js")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block-m", type=float, default=1920.0, help="spatial block side (m)")
    ap.add_argument("--buffer-m", type=float, default=300.0, help="sea strip kept around the coast (m)")
    ap.add_argument("--purity", type=float, default=0.9, help="min WorldCover fraction for a reference pixel")
    ap.add_argument("--n-discovery", type=int, default=4000)
    ap.add_argument("--n-train", type=int, default=30000)
    ap.add_argument("--n-val", type=int, default=10000)
    ap.add_argument("--max-test", type=int, default=200000)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--min-clusters", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--act", choices=["silu", "gelu"], default="silu")
    ap.add_argument("--include-noise", action="store_true",
                    help="also train on pixels HDBSCAN calls noise (soft labels only)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-maps", action="store_true", help="skip full-scene maps and dense labels")
    return ap.parse_args()


def main():
    import torch
    from galapagos_fewshot import mlp

    a = parse()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    T = {}

    # ---------- data, masks, partitions ----------
    sc = data.load_scene(a.scene)
    valid = data.valid_mask(sc)
    zone = data.coastal_zone(sc.land, sc.res, a.buffer_m) & valid
    ref = data.reference_labels(sc, a.purity)
    part, block_id = split.partition_map(sc.shape, sc.transform, a.block_m, a.seed)
    flat_zone, flat_ref, flat_part = zone.ravel(), ref.ravel(), part.ravel()
    cand = {p: np.flatnonzero(flat_zone & (flat_part == p)) for p in (0, 1, 2)}

    refl_all = sc.refl.reshape(len(BANDS), -1).T          # (H*W, 6)
    std = mlp.Standardizer.fit(refl_all[cand[split.TRAIN]])
    std.to_json(out / "standardizer.json")

    # ---------- discovery: NSGA-II over HDBSCAN (unsupervised, train blocks only) ----------
    disc_idx = split.stratified_by_block(cand[split.TRAIN], block_id, a.n_discovery, rng)
    Xd = std(refl_all[disc_idx])
    t0 = time.perf_counter()
    evals, chosen = discovery.run_nsga2(Xd, a.pop, a.gens, a.seed, min_clusters=a.min_clusters)
    T["nsga2_s"] = time.perf_counter() - t0
    evals.to_csv(out / "nsga2_evaluations.csv", index=False)
    t0 = time.perf_counter()
    clusterer = discovery.fit_hdbscan(Xd, chosen, prediction_data=True)
    T["hdbscan_final_fit_s"] = time.perf_counter() - t0
    n_clusters = int(clusterer.labels_.max() + 1)
    dbcv_exact = discovery.exact_dbcv(Xd, clusterer.labels_, seed=a.seed)

    # ---------- training / validation pixels and teacher labels ----------
    tr_idx = rng.choice(cand[split.TRAIN], size=min(a.n_train, cand[split.TRAIN].size), replace=False)
    va_idx = rng.choice(cand[split.VAL], size=min(a.n_val, cand[split.VAL].size), replace=False)
    Xtr, Xva = std(refl_all[tr_idx]), std(refl_all[va_idx])
    lab_tr, _ = hdbscan.approximate_predict(clusterer, Xtr)
    cmap, map_table = mapping.map_clusters(lab_tr, flat_ref[tr_idx], n_clusters)
    map_table.to_csv(out / "cluster_mapping.csv", index=False)
    with open(out / "mapping.json", "w") as f:
        json.dump({"mapping": cmap.tolist(), "classes": CLASSES}, f, indent=2)

    t0 = time.perf_counter()
    Ptr = patches.teacher_soft(clusterer, cmap, Xtr)
    Pva = patches.teacher_soft(clusterer, cmap, Xva)
    T["teacher_soft_labels_s"] = time.perf_counter() - t0
    keep_tr = np.all(np.isfinite(Ptr), 1) & ((lab_tr >= 0) | a.include_noise)
    lab_va, _ = hdbscan.approximate_predict(clusterer, Xva)
    keep_va = np.all(np.isfinite(Pva), 1) & ((lab_va >= 0) | a.include_noise)
    Xtr_k, Ptr_k, Xva_k, Pva_k = Xtr[keep_tr], Ptr[keep_tr], Xva[keep_va], Pva[keep_va]
    ytr_k = Ptr_k.argmax(1)  # hard labels for the rivals: same pixels, same teacher
    missing = [CLASSES[c] for c in range(3) if c not in set(ytr_k.tolist())]
    if missing:
        print("WARNING: the teacher assigns no training pixel to", missing,
              "- the chosen HDBSCAN solution does not cover every macro-class", file=sys.stderr)

    # ---------- physical audit (DVI, MSI) on the training pixels ----------
    audit, audit_by_class, audit_ok = mapping.physical_audit(refl_all[tr_idx], lab_tr, cmap)
    audit.to_csv(out / "audit_per_cluster.csv", index=False)

    # ---------- test pixels: reference labels in test blocks ----------
    te_pool = cand[split.TEST][flat_ref[cand[split.TEST]] >= 0]
    te_idx = te_pool if te_pool.size <= a.max_test else rng.choice(te_pool, a.max_test, replace=False)
    Xte, yte = std(refl_all[te_idx]), flat_ref[te_idx].astype(int)

    results = {}

    # teacher (HDBSCAN membership -> macro-class), evaluated like the students
    Pte_teacher = patches.teacher_soft(clusterer, cmap, Xte)
    ok_t = np.all(np.isfinite(Pte_teacher), 1)
    yhat_t = np.where(ok_t, np.nan_to_num(Pte_teacher).argmax(1), -1)
    results["teacher_hdbscan"] = dict(metrics.accuracy_metrics(yte, yhat_t),
                                      coverage=float(ok_t.mean()))

    # compact MLP
    torch.manual_seed(a.seed)
    net = mlp.CompactMLP(in_dim=len(BANDS), act=a.act)
    info = mlp.train_distill(net, Xtr_k, Ptr_k, Xva_k, Pva_k, epochs=a.epochs, seed=a.seed,
                             device=a.device)
    pd.DataFrame(info["history"]).to_csv(out / "mlp_history.csv", index=False)
    torch.save(net.state_dict(), out / "mlp.pt")
    yhat = mlp.predict_proba(net, Xte, device=a.device).argmax(1)
    results["mlp"] = dict(
        metrics.accuracy_metrics(yte, yhat), params=mlp.n_params(net), train_s=info["seconds"],
        epochs_run=info["epochs_run"], device=info["device"],
        infer_s_per_Mpx_cpu=metrics.seconds_per_million(
            lambda X: mlp.predict_proba(net, X, device="cpu"), Xte),
        teacher_agreement_val=float(np.mean(
            mlp.predict_proba(net, Xva_k, device=a.device).argmax(1) == Pva_k.argmax(1))),
    )

    # KNN
    knn = baselines.make_knn(5)
    t0 = time.perf_counter()
    knn.fit(Xtr_k, ytr_k)
    tk = time.perf_counter() - t0
    results["knn"] = dict(metrics.accuracy_metrics(yte, knn.predict(Xte)),
                          params=baselines.complexity_knn(knn), params_kind="stored values",
                          train_s=tk, infer_s_per_Mpx_cpu=metrics.seconds_per_million(knn.predict, Xte,
                                                                                    min_rows=50_000))

    # XGBoost
    xgb = baselines.make_xgb(a.seed)
    t0 = time.perf_counter()
    xgb.fit(Xtr_k, ytr_k)
    tx = time.perf_counter() - t0
    results["xgboost"] = dict(metrics.accuracy_metrics(yte, xgb.predict(Xte)),
                              params=baselines.complexity_xgb(xgb), params_kind="tree nodes",
                              train_s=tx, infer_s_per_Mpx_cpu=metrics.seconds_per_million(xgb.predict, Xte))
    joblib.dump(dict(clusterer=clusterer, knn=knn, xgb=xgb), out / "models.joblib")

    # ---------- full-scene maps and dense teacher labels for U-Net / Prithvi ----------
    if not a.no_maps:
        zi = np.flatnonzero(flat_zone)
        Xz = std(refl_all[zi])
        t0 = time.perf_counter()
        dense = patches.teacher_hard(clusterer, cmap, Xz)
        T["dense_labels_s"] = time.perf_counter() - t0
        full = np.full(flat_zone.size, -1, dtype=np.int16)
        full[zi] = dense
        data.save_like(out / "teacher_dense_labels.tif", full.reshape(sc.shape), sc)
        full[zi] = mlp.predict_proba(net, Xz, device=a.device).argmax(1)
        data.save_like(out / "mlp_map.tif", full.reshape(sc.shape), sc)
        data.save_like(out / "partition.tif", part, sc, dtype="int8", nodata=-1)

    # ---------- report ----------
    report = dict(
        note="Numbers in this file come from this run only.",
        scene=dict(path=str(a.scene), sha256=sha256(a.scene), shape=list(sc.shape), res_m=sc.res,
                   crs=str(sc.crs)),
        code=dict(version=__version__, sha256=code_hashes()),
        env=dict(python=platform.python_version(),
                 **{pkg: _version(pkg) for pkg in ("torch", "hdbscan", "xgboost", "scikit-learn",
                                                   "pymoo", "numpy", "rasterio")}),
        args=vars(a),
        pixels=dict(zone=int(flat_zone.sum()),
                    zone_by_partition={split.NAMES[p]: int(cand[p].size) for p in cand},
                    reference_pure_by_class={CLASSES[c]: int(np.sum(flat_ref[flat_zone] == c)) for c in range(3)},
                    discovery=int(len(disc_idx)), train_used=int(keep_tr.sum()), val_used=int(keep_va.sum()),
                    test=int(len(te_idx)), test_by_class={CLASSES[c]: int(np.sum(yte == c)) for c in range(3)}),
        discovery=dict(chosen=chosen.__dict__, n_clusters=n_clusters,
                       noise_fraction=float(np.mean(clusterer.labels_ < 0)),
                       dbcv_rel=float(clusterer.relative_validity_), dbcv_exact_subsample=dbcv_exact,
                       n_evaluations=int(len(evals)), n_pareto=int(evals.pareto.sum()),
                       unmapped_clusters=int(np.sum(cmap < 0)),
                       classes_missing_from_teacher=missing,
                       cluster_classes=cmap.tolist()),
        audit=dict(by_class={CLASSES[c]: v for c, v in audit_by_class.items()}, consistent=audit_ok),
        timings_s=T,
        results=results,
    )
    with open(out / "metrics.json", "w") as f:
        json.dump(report, f, indent=2, default=float)
    rows = [dict(model=k, **{m: v[m] for m in ("f1_macro", "kappa", "oa", "f1_macro_land")},
                 params=v.get("params"), train_s=v.get("train_s"),
                 infer_s_per_Mpx_cpu=v.get("infer_s_per_Mpx_cpu")) for k, v in results.items()]
    pd.DataFrame(rows).to_csv(out / "metrics_summary.csv", index=False)
    _plot_pareto(evals, out / "pareto_front.png")
    print(pd.DataFrame(rows).to_string(index=False))
    print("chosen HDBSCAN:", chosen, "| clusters:", n_clusters)


def _plot_pareto(evals, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = evals[evals.feasible]
    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    ax.scatter(f.noise, f.dbcv_rel, s=10, c="#b0b0b0", label="evaluated")
    p = f[f.pareto].sort_values("noise")
    ax.plot(p.noise, p.dbcv_rel, "o-", ms=4, c="#1f5f8b", label="Pareto front")
    c = f[f.chosen]
    ax.scatter(c.noise, c.dbcv_rel, s=80, marker="*", c="#c0392b", zorder=3, label="knee (chosen)")
    ax.set_xlabel("noise fraction")
    ax.set_ylabel("DBCV (relative_validity_)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
