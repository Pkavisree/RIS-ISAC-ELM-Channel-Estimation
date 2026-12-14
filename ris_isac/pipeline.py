"""The proposed two-stage estimator (Algorithm 1) and its one-stage ablation.

Stage 1 (feature refinement):  noisy received signal --standardise--> ELM --> refined signal.
                               The ELM is trained to output the NOISE-FREE signal (eqs. (15)-(19)).
Stage 2 (channel estimation):  refined signal --standardise--> S-EST / C-EST --> channel (eqs. (22)-(29)).

`use_elm=False` skips Stage 1 and feeds the noisy signal directly to the Stage-2 network
(the "direct one-stage approach" of Fig. 4).
"""
from __future__ import annotations

import time

import numpy as np

from . import nn_numpy
from .config import SimConfig
from .data import Dataset
from .elm import ELM
from .estimators import build_estimator, elm_hidden_size


class Standardizer:
    """Feature-wise zero-mean / unit-variance normalisation, eq. (20). Statistics come
    from the training set only and are re-used verbatim at test time."""

    def fit(self, x):
        self.mu = x.mean(0)
        self.sd = x.std(0) + 1e-12
        return self

    def __call__(self, x):
        return (x - self.mu) / self.sd


class Stage1ELM:
    """Standardiser + ELM + target scaling. Maps noisy signal features -> clean signal features."""

    def __init__(self, n_feat, n_hidden, cfg: SimConfig, rng):
        self.std = Standardizer()
        self.elm = ELM(n_feat, n_hidden, n_feat, rng, cfg.elm_weight_scale, cfg.elm_ridge)
        self.rho = 1.0   # target scale (like rho in eq. (26)), so ELM sees O(1) targets

    def fit(self, noisy, clean):
        self.std.fit(noisy)
        self.rho = 1.0 / np.sqrt(np.mean(clean ** 2))
        self.elm.fit(self.std(noisy), clean * self.rho)
        return self

    def refine(self, noisy):
        return self.elm.predict(self.std(noisy)) / self.rho


class Stage2Net:
    """Standardiser + S-EST/C-EST + label scaling rho (eqs. (26), (29))."""

    def __init__(self, link, cfg: SimConfig, rng):
        self.cfg, self.rng = cfg, rng
        self.std = Standardizer()
        self.net = build_estimator(link.name, link.n_sig_feat, link.n_ch_feat, cfg, rng)
        self.rho = 1.0

    def fit(self, x_tr, y_tr, x_va, y_va, logger=None, tag=""):
        self.std.fit(x_tr)
        self.rho = 1.0 / np.sqrt(np.mean(y_tr ** 2))     # scale labels to unit RMS
        c = self.cfg
        return nn_numpy.fit(self.net, self.std(x_tr), y_tr * self.rho, self.std(x_va), y_va * self.rho,
                            lr=c.lr, batch_size=c.batch_size, max_epochs=c.max_epochs,
                            patience=c.patience, rng=self.rng, logger=logger, tag=tag)

    def predict(self, x):
        return self.net.predict(self.std(x).astype(np.float32)).astype(np.float64) / self.rho


class TwoStageEstimator:
    def __init__(self, link, cfg: SimConfig, rng, use_elm: bool = True):
        self.link, self.cfg, self.use_elm = link, cfg, use_elm
        self.stage1 = (Stage1ELM(link.n_sig_feat, elm_hidden_size(link.name, cfg), cfg, rng)
                       if use_elm else None)
        self.stage2 = Stage2Net(link, cfg, rng)
        self.train_time = 0.0
        self.hist = None

    @property
    def label(self):
        return "two-stage" if self.use_elm else "direct"

    def refine(self, noisy):
        return self.stage1.refine(noisy) if self.use_elm else noisy

    def fit(self, train: Dataset, val: Dataset, logger=None):
        t0 = time.time()
        if self.use_elm:
            self.stage1.fit(train.noisy, train.clean)               # Algorithm 1, Stage 1
        t1 = time.time()
        self.hist = self.stage2.fit(self.refine(train.noisy), train.ch,
                                    self.refine(val.noisy), val.ch,
                                    logger=logger, tag=f"{self.link.name}/{self.label}")  # Stage 2
        self.train_time = time.time() - t0
        if logger:
            logger.info("  %s/%s trained: stage1 %.2fs, stage2 %.2fs (%d epochs, %d NN params)",
                        self.link.name, self.label, t1 - t0, time.time() - t1,
                        self.hist["epochs"], self.stage2.net.n_params())
        return self

    def predict(self, noisy):
        """Online testing path of Algorithm 1: refine -> estimate."""
        return self.stage2.predict(self.refine(noisy))
