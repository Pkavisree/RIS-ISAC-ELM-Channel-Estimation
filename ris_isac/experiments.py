"""One function per experiment of Section V. Each returns a plain dict (JSON-serialisable)
that plotting.py turns into the corresponding figure.

  snr_sweep      -> Fig. 3(a) stage-1 NMSE, Fig. 3(b) stage-2 NMSE, Fig. 4 (two-stage vs one-stage)
  hidden_sweep   -> Fig. 5   stage-1 NMSE vs number of ELM hidden neurons
  m_sweep        -> Figs. 6, 7 (NMSE vs M) + timing data for Fig. 10
  n_sweep        -> Fig. 8 (NMSE vs N) + timing data for Fig. 10
  complexity     -> Fig. 9   analytical operation counts

Benchmarks [36] (DNN) and [38] (CGAN) are NOT reproduced - their architectures are not given
in this paper. Baselines implemented here: LS, LS on ELM-refined signal, and the direct
one-stage network (same Stage-2 net without ELM).
"""
from __future__ import annotations

import logging
import time

import numpy as np

from . import complexity as cx
from .config import SimConfig
from .data import make_dataset, split_by_realisation
from .links import make_link
from .metrics import nmse
from .pipeline import Stage1ELM, TwoStageEstimator
from .estimators import elm_hidden_size

log = logging.getLogger("ris_isac")
LINKS = ("sensing", "comm")


def _test_set(link, cfg, snr, seed):
    """Fresh, independent test data at one SNR. For the comm link the K statistically
    identical UEs each contribute `test_samples` realisations."""
    n = cfg.test_samples * (cfg.K if link.name == "comm" else 1)
    return make_dataset(link, np.random.default_rng(seed), n, 1, [snr])


def _train_data(link, cfg, rng):
    ds = make_dataset(link, rng, cfg.Q, cfg.X, cfg.train_snr_db)
    return split_by_realisation(ds, cfg.val_fraction, rng)


def train_and_evaluate(link, cfg: SimConfig, eval_snrs, seed: int, include_direct=True) -> dict:
    """Train two-stage (and optionally direct) estimators once on the training SNRs, then
    evaluate every method at each SNR in `eval_snrs` (which may lie outside training SNRs)."""
    rng = np.random.default_rng(seed)
    train, val = _train_data(link, cfg, rng)
    log.info("[%s] M=%d N=%d  train=%d val=%d samples", link.name, cfg.M, cfg.N, len(train), len(val))

    two = TwoStageEstimator(link, cfg, np.random.default_rng(seed + 1), use_elm=True).fit(train, val, log)
    one = (TwoStageEstimator(link, cfg, np.random.default_rng(seed + 2), use_elm=False).fit(train, val, log)
           if include_direct else None)

    keys = ["stage1_noisy", "stage1_elm", "ls", "elm_ls", "two_stage", "direct"]
    out = {k: [] for k in keys}
    out["snr"] = [float(s) for s in eval_snrs]
    t_two = t_one = 0.0
    n_tot = 0
    for i, snr in enumerate(eval_snrs):
        te = _test_set(link, cfg, snr, seed + 1000 + i)
        refined = two.refine(te.noisy)
        out["stage1_noisy"].append(nmse(te.noisy, te.clean))
        out["stage1_elm"].append(nmse(refined, te.clean))
        out["ls"].append(nmse(link.ls_from_feat(te.noisy), te.ch))
        out["elm_ls"].append(nmse(link.ls_from_feat(refined), te.ch))
        t0 = time.time(); est = two.predict(te.noisy); t_two += time.time() - t0
        out["two_stage"].append(nmse(est, te.ch))
        if one is not None:
            t0 = time.time(); est1 = one.predict(te.noisy); t_one += time.time() - t0
            out["direct"].append(nmse(est1, te.ch))
        n_tot += len(te)
        log.info("  [%s] SNR %6.1f dB | LS %.3e | ELM+LS %.3e | direct %s | two-stage %.3e",
                 link.name, snr, out["ls"][-1], out["elm_ls"][-1],
                 f"{out['direct'][-1]:.3e}" if one is not None else "n/a", out["two_stage"][-1])
    out["train_time_two_stage"] = two.train_time
    out["train_time_direct"] = one.train_time if one else None
    out["infer_s_per_sample_two_stage"] = t_two / n_tot
    out["infer_s_per_sample_direct"] = (t_one / n_tot) if one else None
    out["epochs_two_stage"] = two.hist["epochs"]
    return out


# ------------------------------------------------------------------ experiments
def snr_sweep(cfg: SimConfig) -> dict:
    """Figs. 3 and 4: performance vs SNR over the (extended) test SNR range."""
    res = {}
    for name in LINKS:
        res[name] = train_and_evaluate(make_link(name, cfg), cfg, cfg.test_snr_db, cfg.seed)
    return res


def hidden_sweep(cfg: SimConfig) -> dict:
    """Fig. 5: Stage-1 NMSE vs number of ELM hidden neurons at the sweep SNRs."""
    res = {"hidden": list(cfg.hidden_grid), "snr": list(cfg.sweep_snr_db)}
    for name in LINKS:
        link = make_link(name, cfg)
        rng = np.random.default_rng(cfg.seed)
        train, _ = _train_data(link, cfg, rng)
        tests = {s: _test_set(link, cfg, s, cfg.seed + 2000 + i) for i, s in enumerate(cfg.sweep_snr_db)}
        res[name] = {str(s): [] for s in cfg.sweep_snr_db}
        for h in cfg.hidden_grid:
            s1 = Stage1ELM(link.n_sig_feat, h, cfg, np.random.default_rng(cfg.seed + 3)).fit(train.noisy, train.clean)
            for s in cfg.sweep_snr_db:
                v = nmse(s1.refine(tests[s].noisy), tests[s].clean)
                res[name][str(s)].append(v)
            log.info("  [hidden] %s eta_h=%4d  NMSE %s", name, h,
                     "  ".join(f"{s}dB:{res[name][str(s)][-1]:.3e}" for s in cfg.sweep_snr_db))
    return res


def m_sweep(cfg: SimConfig) -> dict:
    """Figs. 6, 7 (+ Fig. 10 timings): vary the number of BS antennas M (N fixed)."""
    res = {"M": list(cfg.M_grid), "snr": list(cfg.sweep_snr_db), "sensing": [], "comm": []}
    for M in cfg.M_grid:
        cM = cfg.replace(M=M)
        for name in LINKS:
            res[name].append(train_and_evaluate(make_link(name, cM), cM, cfg.sweep_snr_db, cfg.seed))
    return res


def n_sweep(cfg: SimConfig) -> dict:
    """Fig. 8 (+ Fig. 10 timings): vary the number of RIS elements N (M fixed); comm link only."""
    res = {"N": list(cfg.N_grid), "snr": list(cfg.sweep_snr_db), "comm": []}
    for N in cfg.N_grid:
        cN = cfg.replace(N=N)
        res["comm"].append(train_and_evaluate(make_link("comm", cN), cN, cfg.sweep_snr_db, cfg.seed))
    return res


def complexity(cfg: SimConfig) -> dict:
    """Fig. 9: analytical real-multiplication / addition counts (Section IV)."""
    ok_s, ok_c = cx.closed_form_check(cfg)
    log.info("  closed-form eq.(39)/(41) cross-check: sensing=%s comm=%s", ok_s, ok_c)
    res = {"M": list(cfg.M_grid), "N": list(cfg.N_grid), "closed_form_ok": [ok_s, ok_c],
           "sensing": [], "comm": []}
    for M in cfg.M_grid:
        c = cfg.replace(M=M)
        p, d, r = cx.proposed_sensing(c), cx.direct("sensing", c), cx.reference_fc("sensing", c)
        res["sensing"].append(dict(M=M, proposed=p, direct=d, reference=r))
    for N in cfg.N_grid:
        c = cfg.replace(N=N)
        p, d, r = cx.proposed_comm(c), cx.direct("comm", c), cx.reference_fc("comm", c)
        res["comm"].append(dict(N=N, proposed=p, direct=d, reference=r))
    for k in ("sensing", "comm"):
        for row in res[k]:
            log.info("  [%s] %s  proposed total (mult, add) = %s", k, {kk: v for kk, v in row.items() if kk in ('M', 'N')},
                     row["proposed"]["total"])
            if row["reference"]:
                log.info("     reduction vs reference: mult %.1f%%, add %.1f%%",
                         100 * cx.reduction(row["reference"][0], row["proposed"]["total"][0]),
                         100 * cx.reduction(row["reference"][1], row["proposed"]["total"][1]))
    return res
