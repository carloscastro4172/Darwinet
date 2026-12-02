"""NSGA-II-HDBSCAN, knee point, cluster mapping and soft labels."""
import numpy as np
import pytest

from galapagos_fewshot import discovery, mapping


def blobs(n=600, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0, 0, 0, 0, 0], [6, 6, 0, 0, 0, 0], [0, 6, 6, 0, 0, 0],
                        [6, 0, 0, 6, 0, 0]], dtype=float)
    X = np.concatenate([c + rng.normal(0, 0.5, (n, 6)) for c in centers])
    y = np.repeat(np.arange(len(centers)), n)
    return X.astype(np.float32), y


def test_pareto_mask():
    F = np.array([[0, 1], [0.1, 0.1], [1, 0], [0.5, 0.5]])
    assert discovery.pareto_mask(F).tolist() == [True, True, True, False]


def test_knee_point_picks_the_corner():
    F = np.array([[0, 1], [0.05, 0.4], [0.1, 0.1], [0.4, 0.05], [1, 0]])
    assert discovery.knee_point(F) == 2


def test_failure_control_knee_moves_with_front():
    F = np.array([[0, 1], [0.05, 0.4], [0.3, 0.3], [0.4, 0.05], [1, 0]])
    assert discovery.knee_point(F) != 2


def test_nsga2_finds_the_blobs():
    X, y = blobs()
    df, chosen = discovery.run_nsga2(X, pop_size=8, n_gen=4, seed=0)
    cl = discovery.fit_hdbscan(X, chosen, prediction_data=True)
    assert cl.labels_.max() + 1 >= 3
    assert df.pareto.any() and df.chosen.sum() == 1


def test_mapping_recovers_planted_classes():
    rng = np.random.default_rng(0)
    clusters = rng.integers(0, 6, 5000)
    truth = np.array([0, 0, 1, 1, 2, 1])
    ref = truth[clusters].copy()
    flip = rng.random(5000) < 0.1
    ref[flip] = rng.integers(0, 3, flip.sum())
    ref[rng.random(5000) < 0.2] = -1        # unlabelled pixels are ignored
    m, table = mapping.map_clusters(clusters, ref, 6)
    assert m.tolist() == truth.tolist()
    assert table.purity.min() > 0.85


def test_failure_control_shuffled_reference_has_low_purity():
    rng = np.random.default_rng(0)
    clusters = rng.integers(0, 6, 5000)
    ref = rng.permutation(np.array([0, 0, 1, 1, 2, 1])[clusters])
    _, table = mapping.map_clusters(clusters, ref, 6)
    assert table.purity.max() < 0.6


def test_soft_macro_labels():
    mv = np.array([[0.5, 0.3, 0.2, 0.0], [0, 0, 0, 0]])
    P = mapping.soft_macro_labels(mv, np.array([0, 0, 1, -1]))
    assert P[0] == pytest.approx([0.8, 0.2, 0.0])
    assert np.isnan(P[1]).all()
