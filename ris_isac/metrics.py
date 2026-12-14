"""Evaluation metric: normalised MSE, eq. (46)."""
from __future__ import annotations

import numpy as np


def nmse(est: np.ndarray, true: np.ndarray) -> float:
    """E[ ||est - true||_F^2 / ||true||_F^2 ], averaged over samples (rows).
    Rows are [Re|Im] feature vectors, whose 2-norm equals the Frobenius norm of the
    underlying complex matrix."""
    num = np.sum((est - true) ** 2, axis=1)
    den = np.sum(true ** 2, axis=1)
    return float(np.mean(num / den))


def to_db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))
