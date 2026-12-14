"""Extreme Learning Machine (Stage 1), Section III-A, eqs. (9)-(13).

Single-hidden-layer feed-forward net:
  * input weights W and biases b are drawn at random and NEVER trained;
  * hidden output   U = f(Z W^T + b)                  (eqs. (9)/(10)), f = sigmoid;
  * output weights  Lambda = argmin ||U Lambda - Y||_F^2 = pinv(U) Y   (eqs. (12)/(13)).
"""
from __future__ import annotations

import numpy as np


class ELM:
    def __init__(self, n_in: int, n_hidden: int, n_out: int, rng,
                 weight_scale: float = 1.0, ridge: float = 0.0):
        # ASSUMPTION: W ~ N(0,1) * weight_scale / sqrt(n_in) keeps sigmoid units out of
        # saturation for wide inputs (the paper only says "randomly initialised").
        self.W = rng.standard_normal((n_hidden, n_in)) * weight_scale / np.sqrt(n_in)
        self.b = rng.uniform(-1.0, 1.0, n_hidden)
        self.n_out = n_out
        self.ridge = ridge
        self.Lam = None  # output weights, (n_hidden, n_out)

    def hidden(self, Z: np.ndarray) -> np.ndarray:
        """Hidden-layer output matrix U = sigmoid(Z W^T + b), eq. (10)."""
        return 1.0 / (1.0 + np.exp(-(Z @ self.W.T + self.b)))

    def fit(self, Z: np.ndarray, Y: np.ndarray) -> "ELM":
        U = self.hidden(Z)
        if self.ridge > 0:   # optional Tikhonov regularisation (off by default)
            A = U.T @ U + self.ridge * np.eye(U.shape[1])
            self.Lam = np.linalg.solve(A, U.T @ Y)
        else:                # minimum-norm least squares == Moore-Penrose solution, eq. (13)
            self.Lam, *_ = np.linalg.lstsq(U, Y, rcond=1e-10)
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        """Y~ = U~ Lambda, eq. (21)."""
        return self.hidden(Z) @ self.Lam
