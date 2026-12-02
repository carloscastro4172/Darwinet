"""Dense HDBSCAN labels and image patches for the spatial rivals (U-Net, Prithvi).

The fitted HDBSCAN model is propagated to every pixel with
hdbscan.membership_vector, then each patch takes the partition of its centre
pixel; pixels of another partition inside the patch get label -1 (ignored in
the loss), so no label crosses a partition boundary.
"""
import hdbscan
import numpy as np

from .mapping import soft_macro_labels


def teacher_soft(clusterer, mapping, X, chunk=50_000):
    """(n, 3) macro-class probabilities from HDBSCAN membership vectors."""
    out = []
    for i in range(0, len(X), chunk):
        mv = hdbscan.membership_vector(clusterer, X[i:i + chunk])
        out.append(soft_macro_labels(mv, mapping))
    return np.concatenate(out) if out else np.zeros((0, 3))


def teacher_hard(clusterer, mapping, X, chunk=200_000):
    """Hard labels from approximate_predict; -1 for noise."""
    labs = []
    for i in range(0, len(X), chunk):
        lab, _ = hdbscan.approximate_predict(clusterer, X[i:i + chunk])
        labs.append(lab)
    lab = np.concatenate(labs) if labs else np.zeros(0, dtype=int)
    out = np.full(lab.shape, -1, dtype=np.int8)
    ok = lab >= 0
    out[ok] = mapping[lab[ok]]
    return out


def extract_patches(image, labels, partition, size=64, stride=64, min_labeled=0.2):
    """Split (C, H, W) image and (H, W) labels into patches grouped by partition.

    Returns {partition_id: (X[n, C, size, size], Y[n, size, size])}.
    Image NaNs are set to 0; their labels must already be -1.
    """
    C, H, W = image.shape
    out = {}
    for r in range(0, H - size + 1, stride):
        for c in range(0, W - size + 1, stride):
            part = partition[r + size // 2, c + size // 2]
            y = labels[r:r + size, c:c + size].astype(np.int16).copy()
            y[partition[r:r + size, c:c + size] != part] = -1
            if np.mean(y >= 0) < min_labeled:
                continue
            x = np.nan_to_num(image[:, r:r + size, c:c + size], nan=0.0)
            out.setdefault(int(part), ([], []))
            out[int(part)][0].append(x)
            out[int(part)][1].append(y)
    return {k: (np.stack(v[0]).astype(np.float32), np.stack(v[1])) for k, v in out.items()}
