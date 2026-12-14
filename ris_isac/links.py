"""Channel models + received-signal models for the two links of the paper.

Two "links" are modelled, each with its own estimator in the paper:

* SensingLink  - the BS-target-BS channel A (M x M), observed at the ISAC BS, eq. (17).
* CommLink     - the cascaded channel R_k = H diag(b_k) (M x N), observed at UE k, eq. (14).

Every link exposes the same interface so the rest of the pipeline is link-agnostic:
    draw_channels(rng, n)        -> complex channel realisations
    clean_signal(ch)             -> noise-free received signal (the Stage-1 target)
    channel_to_feat / feat_to_channel  -> real (Re | Im) feature vectors <-> complex arrays
    ls_estimate(sig)             -> least-squares channel estimate (baseline)

"Feature vector" convention used everywhere: a complex array of shape (n, ...) is
flattened and stored as [Re(all entries), Im(all entries)] (real, shape (n, 2*size)).
"""
from __future__ import annotations

import numpy as np

from .config import SimConfig
from .pilots import make_pilots


# --------------------------------------------------------------------- helpers
def cplx_to_feat(z: np.ndarray) -> np.ndarray:
    """(n, ...) complex -> (n, 2*size) real  [Re | Im]."""
    f = z.reshape(z.shape[0], -1)
    return np.concatenate([f.real, f.imag], axis=1)


def feat_to_cplx(f: np.ndarray, shape) -> np.ndarray:
    """Inverse of cplx_to_feat."""
    h = f.shape[1] // 2
    return (f[:, :h] + 1j * f[:, h:]).reshape((f.shape[0],) + tuple(shape))


def steering(n: int, angle: float, d_over_lambda: float) -> np.ndarray:
    """ULA steering vector a(theta), eq. (44)."""
    return np.exp(1j * 2 * np.pi * d_over_lambda * np.arange(n) * np.sin(angle))


def path_loss_lin(cfg: SimConfig, i: int) -> float:
    """Linear-scale path loss PL = PL_r (d/d_r)^(-exponent) for link i in {0,1,2}."""
    pl_ref = 10 ** (cfg.pl_ref_db / 10)
    return pl_ref * (cfg.dist_m[i] / cfg.ref_dist_m) ** (-cfg.pl_exp[i])


def rician_channel(rng, n, rows, cols, K, ang_dep, ang_arr, d_over_lambda, pl_lin):
    """Rician channel of eq. (45):
        c = sqrt(PL) * ( sqrt(K/(K+1)) * c_los + sqrt(1/(K+1)) * c_nlos )
    c_los = a(theta_dep) a(theta_arr)^H, c_nlos ~ CN(0,1) i.i.d.  K = 0 -> Rayleigh."""
    los = np.outer(steering(rows, ang_dep, d_over_lambda),
                   steering(cols, ang_arr, d_over_lambda).conj())
    nlos = (rng.standard_normal((n, rows, cols))
            + 1j * rng.standard_normal((n, rows, cols))) / np.sqrt(2)
    return np.sqrt(pl_lin) * (np.sqrt(K / (K + 1)) * los + np.sqrt(1 / (K + 1)) * nlos)


def add_noise(sig: np.ndarray, snr_db: float, rng) -> np.ndarray:
    """Add circular complex AWGN so that EACH sample has the requested SNR:
        SNR = mean(|signal|^2) / sigma^2   (per-sample signal power, per-entry noise).
    (The paper's text does not fully pin down the SNR definition; this one makes the
    LS estimator's NMSE equal 1/SNR with the unitary pilots, a useful sanity check.)"""
    axes = tuple(range(1, sig.ndim))
    p_sig = np.mean(np.abs(sig) ** 2, axis=axes, keepdims=True)
    sigma2 = p_sig / (10 ** (snr_db / 10))
    noise = np.sqrt(sigma2 / 2) * (rng.standard_normal(sig.shape) + 1j * rng.standard_normal(sig.shape))
    return sig + noise


# ------------------------------------------------------------------ base class
class _Link:
    name: str = ""
    sig_shape: tuple = ()
    ch_shape: tuple = ()

    @property
    def n_sig_feat(self) -> int:
        return 2 * int(np.prod(self.sig_shape))

    @property
    def n_ch_feat(self) -> int:
        return 2 * int(np.prod(self.ch_shape))

    def channel_to_feat(self, ch):
        return cplx_to_feat(ch)

    def feat_to_channel(self, f):
        return feat_to_cplx(f, self.ch_shape)

    def ls_from_feat(self, sig_feat):
        """LS estimate from a (noisy or refined) signal *feature* array -> channel features."""
        return cplx_to_feat(self.ls_estimate(feat_to_cplx(sig_feat, self.sig_shape)))


# ---------------------------------------------------------------- sensing link
class SensingLink(_Link):
    """BS-target-BS channel A = alpha a(theta) a(theta)^H, eq. (43).
    Observed at the BS as  Y = A^H V + N, eq. (17) (self-interference assumed cancelled).
    NOTE (paper consistency): the complexity formula (39) implies n_in = n_out = 2MP for
    S-ELM, i.e. ONE sub-frame (M x P) is used as the sensing input, as done here."""
    name = "sensing"

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.pilots = make_pilots(cfg)
        self.sig_shape = (cfg.M, cfg.P)
        self.ch_shape = (cfg.M, cfg.M)
        self.a = steering(cfg.M, cfg.theta_sense, cfg.d_over_lambda)
        self.pl = path_loss_lin(cfg, 0)

    def draw_channels(self, rng, n):
        # reflection coefficient: random phase ~ U[0, 2pi), magnitude from the path loss
        alpha = np.sqrt(self.pl) * np.exp(1j * rng.uniform(0, 2 * np.pi, n))
        return alpha[:, None, None] * np.outer(self.a, self.a.conj())[None]

    def clean_signal(self, A):
        Ah = np.conj(np.swapaxes(A, 1, 2))
        return Ah @ self.pilots.V                                   # A^H V, (n, M, P)

    def ls_estimate(self, Y):
        V = self.pilots.V
        Ah = Y @ V.conj().T / self.pilots.scale ** 2                # V V^H = s^2 I
        return np.conj(np.swapaxes(Ah, 1, 2))


# ------------------------------------------------------------- communication link
class CommLink(_Link):
    """Cascaded channel R_k = H diag(b_k) (M x N); UE-side received signal of the
    C sub-frames stacked:  Y_k = Theta^H R_k^H V + N  in C^{C x P}, eqs. (7), (14)."""
    name = "comm"

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.pilots = make_pilots(cfg)
        self.sig_shape = (cfg.C, cfg.P)
        self.ch_shape = (cfg.M, cfg.N)
        self.pl_H = path_loss_lin(cfg, 1)
        self.pl_b = path_loss_lin(cfg, 2)

    def draw_channels(self, rng, n):
        c = self.cfg
        H = rician_channel(rng, n, c.M, c.N, c.rician_K_H, c.angle_dep, c.angle_arr,
                           c.d_over_lambda, self.pl_H)                          # (n, M, N)
        b = rician_channel(rng, n, c.N, 1, c.rician_K_b, c.angle_dep, c.angle_arr,
                           c.d_over_lambda, self.pl_b)[..., 0]                  # (n, N)
        return H * b[:, None, :]                                                # H diag(b)

    def clean_signal(self, R):
        Rh = np.conj(np.swapaxes(R, 1, 2))                                      # (n, N, M)
        return np.conj(self.pilots.Theta).T @ Rh @ self.pilots.V                # (n, C, P)

    def ls_estimate(self, Y):
        p = self.pilots
        Rh = p.Theta @ Y @ p.V.conj().T / p.scale ** 2   # Theta, V unitary (up to scale)
        return np.conj(np.swapaxes(Rh, 1, 2))


def make_link(name: str, cfg: SimConfig) -> _Link:
    return {"sensing": SensingLink, "comm": CommLink}[name](cfg)
