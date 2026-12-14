#!/usr/bin/env python3
"""Core script: runs the selected experiments of the paper and writes logs, JSON
results and figures into an output folder.

Examples
--------
    python run_simulation.py --preset quick --out outputs_quick
    python run_simulation.py --preset paper --out outputs_paper --experiments snr hidden m n complexity
    python run_simulation.py --preset quick --set M=4 N=30 max_epochs=20 --experiments snr
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np

from ris_isac import experiments as ex
from ris_isac import plotting as pl
from ris_isac.config import PRESETS, SimConfig, make_config

ALL = ["snr", "hidden", "m", "n", "complexity"]


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def _parse_overrides(items):
    """KEY=VALUE pairs; values parsed as Python literals (ints, floats, tuples, None)."""
    import ast
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = ast.literal_eval(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS), default="quick")
    ap.add_argument("--out", default="outputs", help="output folder (logs/, results/, figures/)")
    ap.add_argument("--experiments", nargs="+", choices=ALL, default=ALL)
    ap.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override any SimConfig field")
    args = ap.parse_args()

    out = args.out
    for sub in ("logs", "results", "figures"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    # ---- logging: console + file
    log = logging.getLogger("ris_isac")
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(out, "logs", "run.log"), "w")):
        h.setFormatter(fmt)
        log.addHandler(h)

    cfg = make_config(args.preset, **_parse_overrides(args.set))
    with open(os.path.join(out, "results", "config.json"), "w") as f:
        json.dump(_jsonable(cfg.to_dict()), f, indent=2)
    log.info("preset=%s  experiments=%s  M=%d N=%d K=%d", args.preset, args.experiments, cfg.M, cfg.N, cfg.K)

    fig_dir, res_dir = os.path.join(out, "figures"), os.path.join(out, "results")
    results, t_start = {}, time.time()

    def run(name, fn):
        log.info("=== experiment: %s ===", name)
        t0 = time.time()
        results[name] = fn(cfg)
        with open(os.path.join(res_dir, f"{name}.json"), "w") as f:
            json.dump(_jsonable(results[name]), f, indent=2)
        log.info("=== %s finished in %.1fs ===", name, time.time() - t0)

    if "snr" in args.experiments:
        run("snr_sweep", ex.snr_sweep)
        for fn in (pl.fig3a_stage1, pl.fig3b_stage2, pl.fig4_ablation):
            log.info("figure -> %s", fn(results["snr_sweep"], fig_dir))
    if "hidden" in args.experiments:
        run("hidden_sweep", ex.hidden_sweep)
        log.info("figure -> %s", pl.fig5_hidden(results["hidden_sweep"], fig_dir))
    if "m" in args.experiments:
        run("m_sweep", ex.m_sweep)
        log.info("figure -> %s", pl.fig6_stage1_vs_M(results["m_sweep"], fig_dir))
        log.info("figure -> %s", pl.fig7_stage2_vs_M(results["m_sweep"], fig_dir))
    if "n" in args.experiments:
        run("n_sweep", ex.n_sweep)
        log.info("figure -> %s", pl.fig8_vs_N(results["n_sweep"], fig_dir))
    if "complexity" in args.experiments:
        run("complexity", ex.complexity)
        log.info("figure -> %s", pl.fig9_complexity(results["complexity"], fig_dir))
   
    p = pl.fig10_runtime(results.get("m_sweep"), results.get("n_sweep"), fig_dir)
    if p:
        log.info("figure -> %s", p)

    log.info(
        "ALL DONE in %.1fs. Outputs in %s",
        time.time() - t_start,
        os.path.abspath(out)
    )


if __name__ == "__main__":
    main()
