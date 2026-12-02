"""Stage 3: few-shot adaptation of the compact MLP on a target island.

Modes
  input : only the first Linear (Input -> 64) is trainable ("entrada adaptativa")
  head  : only the last Linear (32 -> 3) is trainable ("cabeza de clasificación")
  full  : every parameter is trainable (control)
L2-SP penalty: lam * sum ||w - w_source||^2 over the trainable parameters.
"""
import copy
import time

import numpy as np
import torch
from torch import nn

MODES = {"input": ("inp.",), "head": ("head.",), "full": ("",)}


def set_trainable(model, mode):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    prefixes = MODES[mode]
    names = []
    for name, p in model.named_parameters():
        p.requires_grad = any(name.startswith(pr) for pr in prefixes)
        if p.requires_grad:
            names.append(name)
    return names


def l2sp_penalty(model, source_state, names):
    params = dict(model.named_parameters())
    return sum(((params[n] - source_state[n]) ** 2).sum() for n in names)


def sample_k_per_class(labels, k, rng, n_classes=3):
    """Indices with k examples of each class (fewer if a class is short)."""
    idx = []
    for c in range(n_classes):
        pool = np.flatnonzero(labels == c)
        if pool.size:
            idx.append(rng.choice(pool, size=min(k, pool.size), replace=False))
    return np.concatenate(idx) if idx else np.zeros(0, dtype=int)


def finetune(source_model, X, y, mode="input", lr=1e-4, lam=1e-2, epochs=200, seed=0,
             device="cpu"):
    """Returns (adapted copy of the model, info dict). The source model is not modified."""
    torch.manual_seed(seed)
    model = copy.deepcopy(source_model).to(device)
    names = set_trainable(model, mode)
    source_state = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    ce = nn.CrossEntropyLoss()
    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        loss = ce(model(Xt), yt)
        if lam > 0:
            loss = loss + lam * l2sp_penalty(model, source_state, names)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad = True
    return model, dict(mode=mode, trainable=names, seconds=time.perf_counter() - t0,
                       n_train=int(len(y)))
