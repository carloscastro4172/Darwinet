"""Compact MLP size, distillation, and few-shot layer freezing with L2-SP."""
import numpy as np
import torch
from sklearn.metrics import f1_score

from galapagos_fewshot import fewshot, mlp


def data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 2, (3, 6))
    y = rng.integers(0, 3, n)
    X = (centers[y] + rng.normal(0, 0.6, (n, 6))).astype(np.float32)
    P = np.eye(3)[y] * 0.9 + 0.1 / 3
    return X, y, P


def test_param_count_matches_architecture():
    # 6*64+64 + 2*64 (LayerNorm) + 64*32+32 + 32*3+3
    assert mlp.n_params(mlp.CompactMLP()) == 448 + 128 + 2080 + 99 == 2755


def test_distillation_learns_soft_labels():
    X, y, P = data()
    net = mlp.CompactMLP()
    mlp.train_distill(net, X[:2000], P[:2000], X[2000:], P[2000:], epochs=40, device="cpu")
    pred = mlp.predict_proba(net, X[2000:], device="cpu").argmax(1)
    assert f1_score(y[2000:], pred, average="macro") > 0.95


def test_failure_control_permuted_targets():
    X, y, P = data()
    rng = np.random.default_rng(1)
    net = mlp.CompactMLP()
    mlp.train_distill(net, X[:2000], P[rng.permutation(2000)], X[2000:], P[2000:], epochs=40,
                      device="cpu")
    pred = mlp.predict_proba(net, X[2000:], device="cpu").argmax(1)
    assert f1_score(y[2000:], pred, average="macro") < 0.6


def _changed(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return {k for k in sa if not torch.equal(sa[k], sb[k])}


def test_input_mode_changes_only_first_layer():
    X, y, _ = data(300)
    src = mlp.CompactMLP()
    new, info = fewshot.finetune(src, X, y, mode="input", lr=1e-3, epochs=20)
    assert _changed(src, new) == {"inp.weight", "inp.bias"}
    assert info["trainable"] == ["inp.weight", "inp.bias"]


def test_head_mode_changes_only_head():
    X, y, _ = data(300)
    src = mlp.CompactMLP()
    new, _ = fewshot.finetune(src, X, y, mode="head", lr=1e-3, epochs=20)
    assert _changed(src, new) == {"head.weight", "head.bias"}


def test_l2sp_keeps_weights_closer_to_source():
    X, y, _ = data(300)
    src = mlp.CompactMLP()
    free, _ = fewshot.finetune(src, X, y, mode="full", lr=1e-2, lam=0.0, epochs=100)
    tied, _ = fewshot.finetune(src, X, y, mode="full", lr=1e-2, lam=10.0, epochs=100)

    def drift(m):
        return sum(((p - q) ** 2).sum().item() for p, q in zip(m.parameters(), src.parameters()))
    assert drift(tied) < 0.5 * drift(free)


def test_l2sp_zero_at_start():
    src = mlp.CompactMLP()
    names = fewshot.set_trainable(src, "full")
    state = {n: p.detach().clone() for n, p in src.named_parameters()}
    assert float(fewshot.l2sp_penalty(src, state, names).detach()) == 0.0


def test_sample_k_per_class():
    rng = np.random.default_rng(0)
    labels = np.r_[np.zeros(50), np.ones(5), np.full(50, 2)].astype(int)
    idx = fewshot.sample_k_per_class(labels, 10, rng)
    assert np.bincount(labels[idx]).tolist() == [10, 5, 10]
