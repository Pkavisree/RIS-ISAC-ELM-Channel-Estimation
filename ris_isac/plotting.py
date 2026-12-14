"""Figure generation (matplotlib, headless). One function per paper figure."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import complexity as cx

TITLE = {"sensing": "Sensing channel A", "comm": "Communication channel $R_k$"}


def _save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def fig3a_stage1(res, outdir):
    """Fig. 3(a): refined-vs-ideal signal NMSE vs SNR."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, k in zip(ax, ("sensing", "comm")):
        r = res[k]
        a.semilogy(r["snr"], r["stage1_noisy"], "k--o", label="Baseline (noisy signal)")
        a.semilogy(r["snr"], r["stage1_elm"], "r-s", label="ELM feature refinement")
        a.set(xlabel="SNR (dB)", ylabel="NMSE", title=TITLE[k] + " - Stage 1"); a.grid(True, which="both", alpha=.3); a.legend()
    return _save(fig, outdir, "fig3a_stage1_nmse_vs_snr.png")


def fig3b_stage2(res, outdir):
    """Fig. 3(b): channel-estimation NMSE vs SNR."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, k in zip(ax, ("sensing", "comm")):
        r = res[k]
        a.semilogy(r["snr"], r["ls"], "k--", marker="x", label="LS")
        a.semilogy(r["snr"], r["elm_ls"], "g-.", marker="^", label="ELM refine + LS")
        a.semilogy(r["snr"], r["direct"], "b-", marker="d", label="Direct one-stage NN")
        a.semilogy(r["snr"], r["two_stage"], "r-", marker="s", label="Proposed two-stage")
        a.axvspan(min(res[k]["snr"]), 5, color="grey", alpha=.07)
        a.axvspan(10, 20, color="orange", alpha=.07)
        a.set(xlabel="SNR (dB)", ylabel="NMSE", title=TITLE[k] + " - Stage 2"); a.grid(True, which="both", alpha=.3); a.legend(fontsize=8)
    return _save(fig, outdir, "fig3b_stage2_nmse_vs_snr.png")


def fig4_ablation(res, outdir):
    """Fig. 4: proposed two-stage vs direct one-stage estimation."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, k in zip(ax, ("sensing", "comm")):
        r = res[k]
        a.semilogy(r["snr"], r["direct"], "b-d", label="Direct one-stage")
        a.semilogy(r["snr"], r["two_stage"], "r-s", label="Proposed two-stage")
        a.set(xlabel="SNR (dB)", ylabel="NMSE", title=TITLE[k]); a.grid(True, which="both", alpha=.3); a.legend()
    return _save(fig, outdir, "fig4_two_stage_vs_one_stage.png")


def fig5_hidden(res, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, k in zip(ax, ("sensing", "comm")):
        for s in res["snr"]:
            a.semilogy(res["hidden"], res[k][str(s)], "-o", label=f"SNR = {s:g} dB")
        a.set(xlabel=r"hidden neurons $\eta_h$", ylabel="NMSE (Stage 1)", title=TITLE[k]); a.grid(True, which="both", alpha=.3); a.legend()
    return _save(fig, outdir, "fig5_stage1_nmse_vs_hidden_neurons.png")


def fig6_stage1_vs_M(res, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, k in zip(ax, ("sensing", "comm")):
        for j, s in enumerate(res["snr"]):
            a.semilogy(res["M"], [r["stage1_elm"][j] for r in res[k]], "-o", label=f"ELM, SNR={s:g} dB")
            a.semilogy(res["M"], [r["stage1_noisy"][j] for r in res[k]], "--x", label=f"noisy, SNR={s:g} dB")
        a.set(xlabel="M", ylabel="NMSE (Stage 1)", title=TITLE[k] + f" (N fixed)"); a.grid(True, which="both", alpha=.3); a.legend(fontsize=8)
    return _save(fig, outdir, "fig6_stage1_nmse_vs_M.png")


def fig7_stage2_vs_M(res, outdir):
    fig, ax = plt.subplots(2, len(res["snr"]), figsize=(5 * len(res["snr"]), 7), squeeze=False)
    for i, k in enumerate(("sensing", "comm")):
        for j, s in enumerate(res["snr"]):
            a = ax[i, j]
            for key, st, lb in (("ls", "k--x", "LS"), ("direct", "b-d", "Direct one-stage"), ("two_stage", "r-s", "Proposed")):
                a.semilogy(res["M"], [r[key][j] for r in res[k]], st, label=lb)
            a.set(xlabel="M", ylabel="NMSE", title=f"{TITLE[k]}, SNR={s:g} dB"); a.grid(True, which="both", alpha=.3); a.legend(fontsize=8)
    return _save(fig, outdir, "fig7_stage2_nmse_vs_M.png")


def fig8_vs_N(res, outdir):
    fig, ax = plt.subplots(1, len(res["snr"]), figsize=(5 * len(res["snr"]), 4), squeeze=False)
    for j, s in enumerate(res["snr"]):
        a = ax[0, j]
        for key, st, lb in (("ls", "k--x", "LS"), ("direct", "b-d", "Direct one-stage"), ("two_stage", "r-s", "Proposed")):
            a.semilogy(res["N"], [r[key][j] for r in res["comm"]], st, label=lb)
        a.set(xlabel="N (RIS elements)", ylabel="NMSE", title=f"{TITLE['comm']}, SNR={s:g} dB, M fixed"); a.grid(True, which="both", alpha=.3); a.legend(fontsize=8)
    return _save(fig, outdir, "fig8_comm_nmse_vs_N.png")


def fig9_complexity(res, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, k, xk in zip(ax, ("sensing", "comm"), ("M", "N")):
        xs = [r[xk] for r in res[k]]
        a.semilogy(xs, [r["proposed"]["total"][0] for r in res[k]], "r-s", label="Proposed total (mult)")
        a.semilogy(xs, [r["proposed"]["total"][1] for r in res[k]], "r--s", label="Proposed total (add)", alpha=.6)
        a.semilogy(xs, [r["proposed"]["stage1"][0] for r in res[k]], "g-^", label="  Stage 1 ELM (mult)")
        a.semilogy(xs, [r["proposed"]["stage2"][0] for r in res[k]], "b-d", label="  Stage 2 NN (mult)")
        if res[k][0]["reference"]:
            a.semilogy(xs, [r["reference"][0] for r in res[k]], "k-o", label="Reference FC (mult)")
        a.set(xlabel=xk, ylabel="real operations", title=TITLE[k] + " - complexity"); a.grid(True, which="both", alpha=.3); a.legend(fontsize=8)
    return _save(fig, outdir, "fig9_complexity.png")


def fig10_runtime(m_res, n_res, outdir):
    """Fig. 10: measured training time and per-sample inference time (proposed vs direct)."""
    series = []   # (x label, xs, results list, title)
    if m_res: series.append(("M", m_res["M"], m_res["sensing"], "Sensing A"))
    if n_res: series.append(("N", n_res["N"], n_res["comm"], "Comm $R_k$"))
    if not series:
        return None
    fig, ax = plt.subplots(2, len(series), figsize=(5.5 * len(series), 7), squeeze=False)
    for j, (xl, xs, rs, ttl) in enumerate(series):
        ax[0, j].plot(xs, [r["train_time_two_stage"] for r in rs], "r-s", label="Proposed two-stage")
        ax[0, j].plot(xs, [r["train_time_direct"] for r in rs], "b-d", label="Direct one-stage")
        ax[0, j].set(xlabel=xl, ylabel="training time (s)", title=ttl + " - training"); ax[0, j].grid(alpha=.3); ax[0, j].legend()
        ax[1, j].plot(xs, [r["infer_s_per_sample_two_stage"] for r in rs], "r-s", label="Proposed two-stage")
        ax[1, j].plot(xs, [r["infer_s_per_sample_direct"] for r in rs], "b-d", label="Direct one-stage")
        ax[1, j].set(xlabel=xl, ylabel="test time / sample (s)", title=ttl + " - inference"); ax[1, j].grid(alpha=.3); ax[1, j].legend()
    return _save(fig, outdir, "fig10_runtime.png")
