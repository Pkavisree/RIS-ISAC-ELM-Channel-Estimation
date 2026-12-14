"""DFT-based pilot matrix V and RIS phase-shift matrix Theta (eqs. (1)-(3))."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SimConfig


def dft_matrix(n: int) -> np.ndarray:
    """Unitary DFT matrix F_n, eq. (1): F[m, k] = exp(-j 2 pi m k / n) / sqrt(n)."""
    idx = np.arange(n)
    return np.exp(-2j * np.pi * np.outer(idx, idx) / n) / np.sqrt(n)


@dataclass
class Pilots:
    V: np.ndarray        # (M, P)  pilot matrix, V = sqrt(p_tx) * F_M  (eq. (2) + TX power)
    Theta: np.ndarray    # (N, C)  RIS phase-shift matrix, Theta = F_N (eq. (3))
    scale: float         # amplitude sqrt(p_tx) applied to the pilots


def make_pilots(cfg: SimConfig) -> Pilots:
    """Pilots follow the paper (P = M, C = N, both DFT based). The BS transmit
    power (20 dBm) is applied as an amplitude scale on V; LS estimators divide it out."""
    scale = float(np.sqrt(cfg.tx_power_w))
    return Pilots(V=scale * dft_matrix(cfg.M), Theta=dft_matrix(cfg.N), scale=scale)
