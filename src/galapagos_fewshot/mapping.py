"""Cluster -> macro-class mapping, soft labels, and the physical audit."""
import numpy as np
import pandas as pd

N_CLASSES = 3  # 0 soil/rock, 1 vegetation, 2 water


def map_clusters(cluster_labels, ref_labels, n_clusters, n_classes=N_CLASSES):
    """Majority reference class for each cluster.

    Uses only pixels with a reference label (>= 0) and a cluster (>= 0).
    Clusters without any referenced pixel map to -1.
    Returns (mapping array of length n_clusters, table DataFrame).
    """
    ok = (cluster_labels >= 0) & (ref_labels >= 0)
    counts = np.zeros((n_clusters, n_classes), dtype=np.int64)
    np.add.at(counts, (cluster_labels[ok], ref_labels[ok]), 1)
    tot = counts.sum(1)
    mapping = np.where(tot > 0, counts.argmax(1), -1)
    purity = np.divide(counts.max(1), tot, out=np.zeros(n_clusters), where=tot > 0)
    table = pd.DataFrame(counts, columns=[f"ref_{c}" for c in range(n_classes)])
    table.insert(0, "cluster", np.arange(n_clusters))
    table["class"] = mapping
    table["purity"] = purity
    return mapping, table


def soft_macro_labels(membership, mapping, n_classes=N_CLASSES):
    """Sum each pixel's cluster membership over the clusters of each class.

    Rows whose mapped membership is zero come back as NaN.
    """
    membership = np.atleast_2d(membership)
    P = np.zeros((membership.shape[0], n_classes))
    for c in range(n_classes):
        cols = np.flatnonzero(mapping == c)
        if cols.size:
            P[:, c] = membership[:, cols].sum(1)
    s = P.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        P = P / s
    P[s[:, 0] <= 0] = np.nan
    return P


def hard_macro_labels(cluster_labels, mapping):
    out = np.full(cluster_labels.shape, -1, dtype=np.int8)
    ok = cluster_labels >= 0
    out[ok] = mapping[cluster_labels[ok]]
    return out


def physical_audit(refl, cluster_labels, mapping):
    """Per-cluster medians of DVI = NIR - Red and MSI = SWIR1 / NIR.

    `refl` is (n, 6) reflectance in band order blue, green, red, nir, swir1, swir2.
    DVI and MSI are not model inputs, but they are functions of the same bands:
    they test spectral plausibility, not independent evidence.
    """
    red, nir, swir1 = refl[:, 2], refl[:, 3], refl[:, 4]
    dvi = nir - red
    with np.errstate(divide="ignore", invalid="ignore"):
        msi = np.where(nir > 0.01, swir1 / nir, np.nan)
    rows = []
    for k in range(len(mapping)):
        m = cluster_labels == k
        rows.append(dict(cluster=k, cls=int(mapping[k]), n=int(m.sum()),
                         dvi_median=float(np.nanmedian(dvi[m])) if m.any() else np.nan,
                         msi_median=float(np.nanmedian(msi[m])) if m.any() else np.nan))
    per_cluster = pd.DataFrame(rows)
    by_class = {}
    hard = hard_macro_labels(cluster_labels, mapping)
    for c in range(N_CLASSES):
        m = hard == c
        by_class[c] = dict(n=int(m.sum()),
                           dvi=float(np.nanmedian(dvi[m])) if m.any() else np.nan,
                           msi=float(np.nanmedian(msi[m])) if m.any() else np.nan)
    v, s, w = by_class[1], by_class[0], by_class[2]
    consistent = bool(v["dvi"] > s["dvi"] > w["dvi"] and v["msi"] < s["msi"])
    return per_cluster, by_class, consistent
