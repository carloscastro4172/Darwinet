"""Accuracy and cost metrics."""
import time

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

LABELS = (0, 1, 2)


def accuracy_metrics(y_true, y_pred, labels=LABELS):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    per_class = f1_score(y_true, y_pred, labels=list(labels), average=None, zero_division=0)
    land = np.isin(y_true, (0, 1))
    return dict(
        n=int(len(y_true)),
        oa=float(np.trace(cm) / cm.sum()) if cm.sum() else float("nan"),
        f1_macro=float(f1_score(y_true, y_pred, labels=list(labels), average="macro",
                                zero_division=0)),
        kappa=float(cohen_kappa_score(y_true, y_pred, labels=list(labels))),
        # Land-only macro F1 over soil/rock and vegetation; water predictions on land count as errors.
        f1_macro_land=float(f1_score(y_true[land], y_pred[land], labels=[0, 1],
                                     average="macro", zero_division=0)) if land.any() else float("nan"),
        f1_per_class=[float(v) for v in per_class],
        confusion=cm.tolist(),
    )


def kappa_from_confusion(cm):
    cm = np.asarray(cm, dtype=float)
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n**2
    return float((po - pe) / (1 - pe))


def seconds_per_million(predict_fn, X, min_rows=200_000, repeats=3):
    """Median wall time of predict_fn per 10^6 rows (rows tiled up to min_rows)."""
    if len(X) < min_rows:
        X = np.tile(X, (int(np.ceil(min_rows / len(X))), 1))[:min_rows]
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(X)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1e6 / len(X))
