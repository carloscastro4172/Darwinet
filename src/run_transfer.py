"""Stages 2 and 3: apply the Stage 1 models to another scene, zero-shot and few-shot.

Stage 2 (cross-sensor): --scene is the Sentinel-2 export of the SAME island.
Stage 3 (new island):   --scene is the Landsat (or S2) export of the target island.

  python src/run_transfer.py --source-run results/stage1_sc \
      --scene data/floreana_landsat30.tif --out results/transfer_floreana

Few-shot samples are drawn from reference pixels of the TRAIN blocks of the
target scene; every score is computed on reference pixels of its TEST blocks.
KNN and XGBoost are refitted on the same k-shot samples (they have no layers to
freeze); the MLP is adapted with each mode in --modes.
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from galapagos_fewshot import BANDS, baselines, data, fewshot, metrics, mlp, patches, split  # noqa: E402


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-run", required=True, help="output folder of run_stage1.py")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--norm", choices=["source", "target"], default="source",
                    help="standardise with the source statistics or with the target scene's own")
    ap.add_argument("--shots", type=int, nargs="+", default=[10, 20, 50, 100])
    ap.add_argument("--modes", nargs="+", default=["input", "head", "full"])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=1e-2, help="L2-SP weight")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--max-test", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    a = parse()
    src = pathlib.Path(a.source_run)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s1 = json.loads((src / "metrics.json").read_text())
    s1a = s1["args"]
    rng = np.random.default_rng(a.seed)

    net = mlp.CompactMLP(in_dim=len(BANDS), act=s1a["act"])
    net.load_state_dict(torch.load(src / "mlp.pt", map_location="cpu"))
    net.eval()
    models = joblib.load(src / "models.joblib")
    cmap = np.array(json.loads((src / "mapping.json").read_text())["mapping"])

    sc = data.load_scene(a.scene)
    zone = data.coastal_zone(sc.land, sc.res, s1a["buffer_m"]) & data.valid_mask(sc)
    ref = data.reference_labels(sc, s1a["purity"]).ravel()
    part, _ = split.partition_map(sc.shape, sc.transform, s1a["block_m"], s1a["seed"])
    fz, fp = zone.ravel(), part.ravel()
    refl = sc.refl.reshape(len(BANDS), -1).T

    if a.norm == "source":
        std = mlp.Standardizer.from_json(src / "standardizer.json")
    else:
        std = mlp.Standardizer.fit(refl[np.flatnonzero(fz & (fp == split.TRAIN))])

    pool = np.flatnonzero(fz & (fp == split.TRAIN) & (ref >= 0))
    te = np.flatnonzero(fz & (fp == split.TEST) & (ref >= 0))
    if te.size > a.max_test:
        te = rng.choice(te, a.max_test, replace=False)
    Xte, yte = std(refl[te]), ref[te].astype(int)
    Xpool, ypool = std(refl[pool]), ref[pool].astype(int)

    # ---------- zero-shot ----------
    zs = {}
    Pt = patches.teacher_soft(models["clusterer"], cmap, Xte)
    okt = np.all(np.isfinite(Pt), 1)
    zs["teacher_hdbscan"] = metrics.accuracy_metrics(yte, np.where(okt, np.nan_to_num(Pt).argmax(1), -1))
    zs["mlp"] = metrics.accuracy_metrics(yte, mlp.predict_proba(net, Xte, device="cpu").argmax(1))
    zs["knn"] = metrics.accuracy_metrics(yte, models["knn"].predict(Xte))
    zs["xgboost"] = metrics.accuracy_metrics(yte, models["xgb"].predict(Xte))

    # ---------- few-shot ----------
    rows = []
    for k in a.shots:
        for r in range(a.repeats):
            idx = fewshot.sample_k_per_class(ypool, k, np.random.default_rng([a.seed, k, r]))
            Xk, yk = Xpool[idx], ypool[idx]
            for mode in a.modes:
                m, info = fewshot.finetune(net, Xk, yk, mode=mode, lr=a.lr, lam=a.lam,
                                           epochs=a.epochs, seed=r)
                res = metrics.accuracy_metrics(yte, mlp.predict_proba(m, Xte, device="cpu").argmax(1))
                rows.append(dict(k=k, repeat=r, model="mlp", mode=mode, n_train=len(yk),
                                 seconds=info["seconds"], **_flat(res)))
            for name, make in (("knn", lambda: baselines.make_knn(min(5, len(yk)))),
                               ("xgboost", lambda: baselines.make_xgb(seed=r))):
                mdl = make()
                t0 = time.perf_counter()
                mdl.fit(Xk, yk)
                secs = time.perf_counter() - t0
                rows.append(dict(k=k, repeat=r, model=name, mode="refit_k_shot", n_train=len(yk),
                                 seconds=secs, **_flat(metrics.accuracy_metrics(yte, mdl.predict(Xte)))))
    fs = pd.DataFrame(rows)
    fs.to_csv(out / "fewshot_runs.csv", index=False)
    summary = (fs.groupby(["model", "mode", "k"])[["f1_macro", "kappa", "f1_macro_land", "seconds"]]
               .agg(["mean", "std"]).round(4))
    summary.to_csv(out / "fewshot_summary.csv")

    report = dict(
        note="Numbers in this file come from this run only.",
        source_run=str(src), source_scene_sha256=s1["scene"]["sha256"],
        scene=dict(path=str(a.scene), sha256=sha256(a.scene), shape=list(sc.shape), res_m=sc.res),
        args=vars(a),
        pixels=dict(fewshot_pool=int(pool.size), test=int(te.size),
                    test_by_class=np.bincount(yte, minlength=3).tolist()),
        zero_shot=zs,
    )
    (out / "transfer.json").write_text(json.dumps(report, indent=2, default=float))
    _plot(fs, zs, out / "fewshot_curve.png")
    print(pd.DataFrame({k: {m: v[m] for m in ("f1_macro", "kappa", "f1_macro_land")}
                        for k, v in zs.items()}).T.to_string())
    print(summary.to_string())


def _flat(res):
    return {k: v for k, v in res.items() if k in ("f1_macro", "kappa", "oa", "f1_macro_land")}


def _plot(fs, zs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4), dpi=150)
    for (model, mode), g in fs.groupby(["model", "mode"]):
        s = g.groupby("k").f1_macro.agg(["mean", "std"])
        ax.errorbar(s.index, s["mean"], yerr=s["std"], marker="o", ms=3, capsize=2,
                    label=f"{model} ({mode})")
    ax.axhline(zs["mlp"]["f1_macro"], ls="--", c="k", lw=0.8, label="MLP zero-shot")
    ax.set_xscale("log")
    ax.set_xlabel("reference samples per class (k)")
    ax.set_ylabel("macro F1 on target test blocks")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
