"""Minimal NumPy neural-network engine (no deep-learning framework required).

Provides exactly what Stage 2 needs:
  * Dense layer (tanh or linear)
  * Conv1D layer: single input channel, F_n filters of size F_z, stride F_s, tanh, with
    the "flatten" step folded in (output is (batch, L_out * F_n))
  * Sequential container with manual back-propagation
  * Adam optimiser and a mini-batch trainer with early stopping (Section III-B-2)
Arrays are float32 for speed/memory.
"""
from __future__ import annotations

import copy
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# ----------------------------------------------------------------------- layers
class Dense:
    def __init__(self, n_in, n_out, act, rng):
        lim = np.sqrt(6.0 / (n_in + n_out))                       # Glorot-uniform
        self.W = rng.uniform(-lim, lim, (n_in, n_out)).astype(np.float32)
        self.b = np.zeros(n_out, np.float32)
        self.act = act                                            # "tanh" | "linear"
        self.n_out = n_out

    def forward(self, x):
        self.x = x
        z = x @ self.W + self.b
        self.y = np.tanh(z) if self.act == "tanh" else z
        return self.y

    def backward(self, dy):
        dz = dy * (1.0 - self.y ** 2) if self.act == "tanh" else dy
        self.gW = self.x.T @ dz
        self.gb = dz.sum(0)
        return dz @ self.W.T

    def params(self):
        return [self.W, self.b]

    def grads(self):
        return [self.gW, self.gb]


class Conv1D:
    """1-D convolution over a (batch, L) input (1 channel) -> tanh -> flatten.
    L_out = floor((L - F_z) / F_s) + 1, matching eq. (36)."""

    def __init__(self, length, kernel, filters, stride, rng):
        self.kernel, self.stride, self.filters = kernel, stride, filters
        self.l_out = (length - kernel) // stride + 1
        self.n_out = self.l_out * filters
        lim = np.sqrt(6.0 / (kernel + filters))
        self.W = rng.uniform(-lim, lim, (kernel, filters)).astype(np.float32)
        self.b = np.zeros(filters, np.float32)

    def _windows(self, x):
        return sliding_window_view(x, self.kernel, axis=1)[:, ::self.stride, :]   # (B, L_out, F_z)

    def forward(self, x):
        self.x = x
        z = self._windows(x) @ self.W + self.b                    # (B, L_out, F_n)
        self.y = np.tanh(z)
        return self.y.reshape(x.shape[0], -1)

    def backward(self, dy):
        B = dy.shape[0]
        dz = dy.reshape(B, self.l_out, self.filters) * (1.0 - self.y ** 2)
        win = np.ascontiguousarray(self._windows(self.x)).reshape(-1, self.kernel)
        self.gW = win.T @ dz.reshape(-1, self.filters)
        self.gb = dz.sum((0, 1))
        return None                                               # first layer: no input grad needed

    def params(self):
        return [self.W, self.b]

    def grads(self):
        return [self.gW, self.gb]


# -------------------------------------------------------------------- container
class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def backward(self, dy):
        for l in reversed(self.layers):
            dy = l.backward(dy)

    def params(self):
        return [p for l in self.layers for p in l.params()]

    def grads(self):
        return [g for l in self.layers for g in l.grads()]

    def n_params(self):
        return int(sum(p.size for p in self.params()))

    def predict(self, x, batch=1024):
        out = [self.forward(x[i:i + batch]) for i in range(0, len(x), batch)]
        return np.concatenate(out)


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


# ---------------------------------------------------------------------- trainer
def fit(model: Sequential, Xtr, Ytr, Xva, Yva, *, lr, batch_size, max_epochs, patience,
        rng, logger=None, tag=""):
    """Mini-batch Adam training on the MSE loss, eq. (28).
    Random mini-batches each epoch (decorrelates samples). Early stopping: halt if the
    validation loss has not improved for `patience` consecutive epochs, or after
    `max_epochs`; the best-validation weights are restored. Returns a history dict."""
    Xtr, Ytr = Xtr.astype(np.float32), Ytr.astype(np.float32)
    Xva, Yva = Xva.astype(np.float32), Yva.astype(np.float32)
    opt = Adam(model.params(), lr)
    n = len(Xtr)
    best, best_w, bad = np.inf, None, 0
    hist = {"train_loss": [], "val_loss": []}
    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        perm = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            pred = model.forward(Xtr[idx])
            diff = pred - Ytr[idx]
            tot += float(np.sum(diff ** 2))
            model.backward(2.0 * diff / len(idx))     # d/dpred of mean_b ||pred-y||^2
            opt.step(model.grads())
        tr = tot / (n * Ytr.shape[1])
        va = float(np.mean((model.predict(Xva) - Yva) ** 2))
        hist["train_loss"].append(tr)
        hist["val_loss"].append(va)
        if va < best:
            best, bad = va, 0
            best_w = [p.copy() for p in model.params()]
        else:
            bad += 1
        if logger and (ep == 1 or ep % 10 == 0):
            logger.info("    [%s] epoch %3d  train_mse=%.4e  val_mse=%.4e  (%.1fs)",
                        tag, ep, tr, va, time.time() - t0)
        if bad >= patience:
            if logger:
                logger.info("    [%s] early stop at epoch %d (best val_mse=%.4e)", tag, ep, best)
            break
    for p, w in zip(model.params(), best_w):          # restore best weights
        p[...] = w
    hist["epochs"] = len(hist["val_loss"])
    hist["best_val"] = best
    return hist
