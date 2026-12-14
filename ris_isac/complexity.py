"""Analytical computational-complexity model of Section IV (eqs. (32)-(42), (47)).

Counts REAL multiplications (C_M) and REAL additions (C_A) per forward pass.
"""
from __future__ import annotations

from .config import SimConfig


# ------------------------------------------------------------- building blocks
def elm_complexity(n_in, n_h, n_out):
    """Eqs. (32), (33)."""
    return n_h * (n_in + n_out), n_h * (n_in + n_out + 1) + n_out


def fc_complexity(layers):
    """Fully-connected net with the given layer widths (eqs. (34), (35))."""
    mult = sum(a * b for a, b in zip(layers[:-1], layers[1:]))
    add = mult + sum(layers[1:])
    return mult, add


def conv_out_len(n_in, Fz, Fs):
    """Eq. (36): eta_F = floor((eta_1 - F_z) / F_s) + 1."""
    return (n_in - Fz) // Fs + 1


def cest_complexity(n_in, Fz, Fs, Fn, n_ff, n_out):
    """Eqs. (37), (38) as printed in the paper (eta_3 = FF width, eta_4 = output size)."""
    eF = conv_out_len(n_in, Fz, Fs)
    mult = (Fz + n_ff) * eF * Fn + n_ff * n_out
    add = (Fz + n_ff + 1) * eF * Fn + (n_out + 1) * n_ff + n_out
    return mult, add


# ------------------------------------------------------ complete architectures
def proposed_sensing(cfg: SimConfig):
    """Eqs. (39)-(40): S-ELM + S-EST."""
    n = 2 * cfg.M * cfg.P
    m1, a1 = elm_complexity(n, cfg.elm_hidden_S, n)
    m2, a2 = fc_complexity([n, cfg.est_hidden_S, 2 * cfg.M ** 2])
    return dict(stage1=(m1, a1), stage2=(m2, a2), total=(m1 + m2, a1 + a2))


def proposed_comm(cfg: SimConfig):
    """Eqs. (41)-(42): C-ELM + C-EST."""
    n = 2 * cfg.P * cfg.C
    m1, a1 = elm_complexity(n, cfg.elm_hidden_C, n)
    m2, a2 = cest_complexity(n, cfg.cnn_kernel, cfg.cnn_stride, cfg.cnn_filters,
                             cfg.cnn_ff, 2 * cfg.M * cfg.N)
    return dict(stage1=(m1, a1), stage2=(m2, a2), total=(m1 + m2, a1 + a2))


def direct(link_name: str, cfg: SimConfig):
    """One-stage ablation (Stage-2 network only) - complexity of the same S-EST / C-EST."""
    p = proposed_sensing(cfg) if link_name == "sensing" else proposed_comm(cfg)
    return p["stage2"]


def reference_fc(link_name: str, cfg: SimConfig):
    """Optional user-supplied plain FC reference (stand-in for benchmark [36])."""
    hid = cfg.ref_fc_hidden_sensing if link_name == "sensing" else cfg.ref_fc_hidden_comm
    if hid is None:
        return None
    n_in = 2 * cfg.M * cfg.P if link_name == "sensing" else 2 * cfg.P * cfg.C
    n_out = 2 * cfg.M ** 2 if link_name == "sensing" else 2 * cfg.M * cfg.N
    return fc_complexity([n_in, *hid, n_out])


def reduction(c_ref: float, c_prop: float) -> float:
    """Eq. (47): relative complexity reduction w.r.t. a reference."""
    return (c_ref - c_prop) / c_ref


def closed_form_check(cfg: SimConfig):
    """Cross-check the layer-wise counts against the paper's closed forms (39)/(41)
    (multiplications). Returns (ok_sensing, ok_comm)."""
    M, N, P, C = cfg.M, cfg.N, cfg.P, cfg.C
    s = proposed_sensing(cfg)["total"][0]
    s_cf = 4 * cfg.elm_hidden_S * M * P + cfg.est_hidden_S * (2 * M * P + 2 * M ** 2)
    eF = conv_out_len(2 * P * C, cfg.cnn_kernel, cfg.cnn_stride)
    c = proposed_comm(cfg)["total"][0]
    c_cf = (4 * cfg.elm_hidden_C * P * C + (cfg.cnn_kernel + cfg.cnn_ff) * eF * cfg.cnn_filters
            + cfg.cnn_ff * 2 * M * N)
    return s == s_cf, c == c_cf
