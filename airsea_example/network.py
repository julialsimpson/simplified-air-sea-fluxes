"""
network.py — the 6-16-3 tanh network, written in NumPy so every step is visible.

Created: 2026-12-11
Goal:
    Pretrain on synthetic data, fine-tune on observations with the first layer
    frozen or trainable, and measure how much of the first layer points at each
    input (the "first-layer sensitivity" of the paper, Eq. 6).

Inputs:  standardized feature matrix X (n x 6), standardized targets Y (n x 3).
Outputs: a trained MLP; per-epoch validation history; sensitivity shares.

Decisions and assumptions:
    # DECISION: same architecture as the research version: 6 inputs, one hidden
    #   layer of 16 tanh units, 3 outputs, 163 parameters.
    # DECISION: Adam on mean-squared error with weight decay and early stopping
    #   on validation loss. The research version selects on validation R^2.
    # LIMITATION: NumPy only, no GPU. Fine for 163 parameters.

References:
    Kingma and Ba (2015), Adam. Ainsworth et al. (2023), Git Re-Basin
    (why permutation-invariant statistics are needed across networks).

Modifications: (none)
"""
from __future__ import annotations

import copy

import numpy as np


class MLP:
    def __init__(self, n_in=6, n_hidden=16, n_out=3, seed=42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(1 / n_in), (n_hidden, n_in))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(1 / n_hidden), (n_out, n_hidden))
        self.b2 = np.zeros(n_out)

    @property
    def params(self):
        return ["W1", "b1", "W2", "b2"]

    def n_parameters(self):
        return sum(getattr(self, p).size for p in self.params)

    def forward(self, X):
        H = np.tanh(X @ self.W1.T + self.b1)
        return H @ self.W2.T + self.b2, H

    def predict(self, X):
        return self.forward(X)[0]

    def grads(self, X, Y):
        Yhat, H = self.forward(X)
        n = X.shape[0]
        dY = 2.0 * (Yhat - Y) / (n * Y.shape[1])
        g = {"W2": dY.T @ H, "b2": dY.sum(0)}
        dH = (dY @ self.W2) * (1 - H**2)
        g["W1"] = dH.T @ X
        g["b1"] = dH.sum(0)
        return g


def mse(model, X, Y):
    return float(np.mean((model.predict(X) - Y) ** 2))


def train(model, X, Y, Xv, Yv, *, lr=1e-2, epochs=100, batch=256, weight_decay=1e-4,
          patience=25, freeze_first=False, seed=42, record=None):
    """Adam training with early stopping. Returns (best model, history).

    record: optional function(model) -> dict, evaluated every epoch and stored in
    history (used to follow first-layer sensitivity through fine-tuning).
    """
    rng = np.random.default_rng(seed)
    trainable = ["W2", "b2"] if freeze_first else model.params
    m = {p: np.zeros_like(getattr(model, p)) for p in trainable}
    v = {p: np.zeros_like(getattr(model, p)) for p in trainable}
    b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
    best, best_loss, wait, history = copy.deepcopy(model), np.inf, 0, []
    for epoch in range(1, epochs + 1):
        idx = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            j = idx[s:s + batch]
            g = model.grads(X[j], Y[j])
            t += 1
            for p in trainable:
                w = getattr(model, p)
                gp = g[p] + weight_decay * w
                m[p] = b1 * m[p] + (1 - b1) * gp
                v[p] = b2 * v[p] + (1 - b2) * gp**2
                mh, vh = m[p] / (1 - b1**t), v[p] / (1 - b2**t)
                setattr(model, p, w - lr * mh / (np.sqrt(vh) + eps))
        val = mse(model, Xv, Yv)
        row = {"epoch": epoch, "val_mse": val}
        if record:
            row.update(record(model))
        history.append(row)
        if val < best_loss - 1e-6:
            best, best_loss, wait = copy.deepcopy(model), val, 0
            best.best_epoch = epoch
        else:
            wait += 1
            if patience and wait >= patience:
                break
    return best, history


def first_layer_sensitivity(model, names):
    """s_j = ||W1[:, j]|| / sum_k ||W1[:, k]|| (paper Eq. 6). Permutation-invariant."""
    norms = np.linalg.norm(model.W1, axis=0)
    return dict(zip(names, norms / norms.sum()))


def r2(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return 1.0 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)
