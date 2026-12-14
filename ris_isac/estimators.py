"""Stage-2 architectures (Section III-B-2, Table II).

S-EST (sensing):       FNN   2MP -> 100 (tanh) -> 2M^2 (linear)
C-EST (communication): CNN   2PC -> Conv1D(132 filters, size 4, tanh) -> flatten
                             -> FF(900, linear) -> 2MN (linear)
"""
from __future__ import annotations

from .config import SimConfig
from .nn_numpy import Conv1D, Dense, Sequential


def build_estimator(link_name: str, n_in: int, n_out: int, cfg: SimConfig, rng) -> Sequential:
    if link_name == "sensing":
        return Sequential([
            Dense(n_in, cfg.est_hidden_S, "tanh", rng),
            Dense(cfg.est_hidden_S, n_out, "linear", rng),
        ])
    conv = Conv1D(n_in, cfg.cnn_kernel, cfg.cnn_filters, cfg.cnn_stride, rng)
    return Sequential([
        conv,                                           # conv + tanh + flatten
        Dense(conv.n_out, cfg.cnn_ff, "linear", rng),   # FF layer, linear activation
        Dense(cfg.cnn_ff, n_out, "linear", rng),        # output layer
    ])


def elm_hidden_size(link_name: str, cfg: SimConfig) -> int:
    """Table I: S-ELM uses elm_hidden_S neurons, C-ELM uses elm_hidden_C."""
    return cfg.elm_hidden_S if link_name == "sensing" else cfg.elm_hidden_C
