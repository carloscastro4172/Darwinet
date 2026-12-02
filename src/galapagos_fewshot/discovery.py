"""NSGA-II search over HDBSCAN hyperparameters.

Objectives (both minimised by pymoo):
  f1 = -DBCV  (HDBSCAN's relative_validity_, a fast DBCV approximation that
               its documentation says is only for comparing hyperparameter
               choices on the same data)
  f2 = noise fraction
Solutions with fewer than `min_clusters` clusters get the worst value on both.
The final solution is the knee point of the Pareto front, fixed in advance.
"""
import time
from dataclasses import asdict, dataclass

import hdbscan
import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize


@dataclass(frozen=True)
class HDBParams:
    min_cluster_size: int
    min_samples: int
    cluster_selection_epsilon: float
    cluster_selection_method: str


@dataclass
class SearchSpace:
    mcs: tuple = (15, 400)       # min_cluster_size
    ms: tuple = (1, 60)          # min_samples (capped at min_cluster_size)
    eps: tuple = (0.0, 0.5)      # cluster_selection_epsilon, standardised units

    def decode(self, x):
        x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        mcs = int(round(self.mcs[0] + x[0] * (self.mcs[1] - self.mcs[0])))
        ms = int(round(self.ms[0] + x[1] * (self.ms[1] - self.ms[0])))
        eps = round(float(self.eps[0] + x[2] * (self.eps[1] - self.eps[0])), 3)
        method = "eom" if x[3] < 0.5 else "leaf"
        return HDBParams(mcs, min(ms, mcs), eps, method)


def fit_hdbscan(X, p, prediction_data=False):
    return hdbscan.HDBSCAN(
        min_cluster_size=p.min_cluster_size, min_samples=p.min_samples,
        cluster_selection_epsilon=p.cluster_selection_epsilon,
        cluster_selection_method=p.cluster_selection_method,
        gen_min_span_tree=True, prediction_data=prediction_data,
        core_dist_n_jobs=1,
    ).fit(X)


def score(X, p, min_clusters=3):
    t0 = time.perf_counter()
    cl = fit_hdbscan(X, p)
    labels = cl.labels_
    n_clusters = int(labels.max() + 1)
    noise = float(np.mean(labels < 0))
    dbcv = float(cl.relative_validity_) if n_clusters >= 2 else -1.0
    if not np.isfinite(dbcv):
        dbcv = -1.0
    feasible = n_clusters >= min_clusters
    return dict(**asdict(p), n_clusters=n_clusters, noise=noise, dbcv_rel=dbcv,
                feasible=feasible, seconds=time.perf_counter() - t0)


class HDBSCANProblem(ElementwiseProblem):
    def __init__(self, X, space, min_clusters=3):
        super().__init__(n_var=4, n_obj=2, xl=np.zeros(4), xu=np.ones(4))
        self.X, self.space, self.min_clusters = X, space, min_clusters
        self.cache, self.log = {}, []

    def _evaluate(self, x, out, *args, **kwargs):
        p = self.space.decode(x)
        if p not in self.cache:
            r = score(self.X, p, self.min_clusters)
            self.cache[p] = r
            self.log.append(r)
        r = self.cache[p]
        out["F"] = [-r["dbcv_rel"], r["noise"]] if r["feasible"] else [1.0, 1.0]


def pareto_mask(F):
    """Non-dominated rows of F (minimisation)."""
    F = np.asarray(F, dtype=float)
    keep = np.ones(len(F), dtype=bool)
    for i in range(len(F)):
        if not keep[i]:
            continue
        dominated = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        if dominated.any():
            keep[i] = False
    return keep


def knee_point(F):
    """Index of the knee of a 2-objective front: the point farthest from the
    straight line joining the two extreme points, after min-max normalisation."""
    F = np.asarray(F, dtype=float)
    if len(F) <= 2:
        return int(np.argmin(F.sum(1)))
    lo, hi = F.min(0), F.max(0)
    G = (F - lo) / np.where(hi > lo, hi - lo, 1.0)
    a, b = G[np.argmin(G[:, 0])], G[np.argmin(G[:, 1])]
    d = b - a
    norm = np.hypot(*d)
    if norm == 0:
        return int(np.argmin(G.sum(1)))
    dist = np.abs(d[0] * (G[:, 1] - a[1]) - d[1] * (G[:, 0] - a[0])) / norm
    return int(np.argmax(dist))


def run_nsga2(X, pop_size=24, n_gen=15, seed=0, space=None, min_clusters=3):
    """Returns (all_evaluations DataFrame with a `pareto` column, chosen HDBParams)."""
    space = space or SearchSpace()
    problem = HDBSCANProblem(X, space, min_clusters)
    minimize(problem, NSGA2(pop_size=pop_size), ("n_gen", n_gen), seed=seed, verbose=False)
    df = pd.DataFrame(problem.log)
    feas = df[df.feasible].copy()
    if feas.empty:
        raise RuntimeError("No HDBSCAN setting produced the minimum number of clusters")
    F = np.c_[-feas.dbcv_rel.values, feas.noise.values]
    pm = pareto_mask(F)
    df["pareto"] = False
    df.loc[feas.index[pm], "pareto"] = True
    front = feas[pm]
    k = knee_point(np.c_[-front.dbcv_rel.values, front.noise.values])
    df["chosen"] = False
    df.loc[front.index[k], "chosen"] = True
    row = front.iloc[k]
    chosen = HDBParams(int(row.min_cluster_size), int(row.min_samples),
                       float(row.cluster_selection_epsilon), str(row.cluster_selection_method))
    return df, chosen


def exact_dbcv(X, labels, max_n=3000, seed=0):
    """Full DBCV (hdbscan.validity.validity_index) on a subsample, for reporting."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(max_n, len(X)), replace=False)
    lab = labels[idx]
    keep = lab >= 0
    if len(np.unique(lab[keep])) < 2:
        return float("nan")
    return float(hdbscan.validity.validity_index(X[idx][keep].astype(np.float64), lab[keep]))
