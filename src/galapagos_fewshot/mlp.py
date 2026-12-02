"""Compact MLP: Input -> 64 -> LayerNorm -> 32 -> 3, SiLU/GELU and Dropout.

Trained by distillation from HDBSCAN soft labels (soft cross-entropy, which
equals KL divergence up to the constant entropy of the targets).
"""
import copy
import json
import time

import numpy as np
import torch
from torch import nn


class Standardizer:
    def __init__(self, mean, std):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    @classmethod
    def fit(cls, X):
        std = X.std(0)
        return cls(X.mean(0), np.where(std > 0, std, 1.0))

    def __call__(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump({"mean": self.mean.tolist(), "std": self.std.tolist()}, f, indent=2)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(d["mean"], d["std"])


class CompactMLP(nn.Module):
    def __init__(self, in_dim=6, h1=64, h2=32, n_classes=3, act="silu", dropout=0.1):
        super().__init__()
        Act = {"silu": nn.SiLU, "gelu": nn.GELU}[act]
        self.inp = nn.Linear(in_dim, h1)      # "entrada adaptativa" in few-shot
        self.norm = nn.LayerNorm(h1)
        self.hid = nn.Linear(h1, h2)
        self.head = nn.Linear(h2, n_classes)  # "cabeza de clasificación" in few-shot
        self.act1, self.act2 = Act(), Act()
        self.drop1, self.drop2 = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x):
        x = self.drop1(self.act1(self.norm(self.inp(x))))
        x = self.drop2(self.act2(self.hid(x)))
        return self.head(x)


def n_params(model, trainable_only=False):
    return int(sum(p.numel() for p in model.parameters()
                   if p.requires_grad or not trainable_only))


def soft_cross_entropy(logits, target):
    return -(target * torch.log_softmax(logits, dim=1)).sum(1).mean()


def _device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def train_distill(model, X_tr, P_tr, X_va, P_va, epochs=60, lr=1e-3, weight_decay=1e-4,
                  batch_size=1024, patience=8, seed=0, device="auto"):
    """Fit on soft targets; early stopping on the validation soft-label loss.

    Validation targets are HDBSCAN soft labels from the validation blocks, so
    the reference map is not used for model selection.
    """
    device = _device(device)
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    Xt = torch.as_tensor(X_tr, device=device)
    Pt = torch.as_tensor(P_tr, dtype=torch.float32, device=device)
    Xv = torch.as_tensor(X_va, device=device)
    Pv = torch.as_tensor(P_va, dtype=torch.float32, device=device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, bad, hist = np.inf, None, 0, []
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g).to(device)
        tot = 0.0
        for i in range(0, len(Xt), batch_size):
            b = perm[i:i + batch_size]
            loss = soft_cross_entropy(model(Xt[b]), Pt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl = soft_cross_entropy(model(Xv), Pv).item()
        hist.append(dict(epoch=ep, train_loss=tot / len(Xt), val_loss=vl))
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return dict(history=hist, seconds=time.perf_counter() - t0, best_val_loss=best,
                epochs_run=len(hist), device=device)


@torch.no_grad()
def predict_proba(model, X, batch_size=262144, device="auto"):
    device = _device(device)
    model.to(device).eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], device=device)
        out.append(torch.softmax(model(xb), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.head.out_features))
