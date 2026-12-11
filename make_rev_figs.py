"""
make_rev_figs.py -- publication figures for paper_sst_rev.tex

  fig1_complementarity.pdf : demo realisation under red noise (level vs structural)
  fig2_synthetic.pdf       : level-change completeness + structural-change precision
  fig3_realdata.pdf        : real-data injection-recovery vs amplitude

Author: Jian Yu
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sst_vs_bayesian_blocks import sst_score, _local_maxima, detect_bb, inject_flare
from sst_rednoise_injection import (timmer_konig, red_null, freq_step,
                                    qpo_onoff, level_step)

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "lines.linewidth": 1.0,
    "axes.linewidth": 0.7,
    "font.family": "serif",
})

B1_THR, B1_P0, B1_SIG = 3.2, 1.7e-11, 1.044


def wilson_ci(p, n, z=1.96):
    """Wilson 95% confidence interval for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _ci_err(p, n):
    lo, hi = wilson_ci(p, n)
    return np.array([[p - lo], [hi - p]])


def _run_sst(x, thr):
    return _local_maxima(np.nan_to_num(sst_score(x), nan=0.0), thr, 5)


def fig1_demo(seed=11, n=600, beta=1.0, wsigma=0.3):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    t0 = n // 2

    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.6))

    x = red_null(n, beta, wsigma, rng)
    xf = inject_flare(x, t0, 5.0, 0.0, 40.0)
    z = sst_score(xf)
    bb = detect_bb(t, xf, B1_SIG, p0=B1_P0)
    sst = _run_sst(xf, B1_THR)

    ax = axes[0, 0]
    ax.plot(t, xf, color="0.55", lw=0.7)
    for e in bb:
        ax.axvline(e, color="tab:blue", alpha=0.55, lw=0.7)
    ax.axvline(t0, color="tab:red", ls="--", lw=1.0)
    ax.set_title("(a) Level change: BB edge at onset")
    ax.set_ylabel("signal")

    ax = axes[0, 1]
    ax.plot(t, z, color="k", lw=0.8)
    ax.axhline(B1_THR, color="tab:red", ls=":", lw=0.8)
    ax.axvline(t0, color="tab:red", ls="--", lw=0.8)
    for s in sst:
        ax.plot(s, z[s], "x", color="tab:red", ms=5)
    ax.set_title("SST score (spike at onset)")
    ax.set_ylabel("S(t)")

    x = red_null(n, beta, wsigma, rng) + freq_step(n, t0, 0.05, 0.15, 4.0)
    z = sst_score(x)
    bb = detect_bb(t, x, B1_SIG, p0=B1_P0)
    sst = _run_sst(x, B1_THR)

    ax = axes[1, 0]
    ax.plot(t, x, color="0.55", lw=0.7)
    for e in bb:
        ax.axvline(e, color="tab:blue", alpha=0.55, lw=0.7)
    ax.axvline(t0, color="tab:red", ls="--", lw=1.0)
    ax.set_title("(b) Frequency change: BB floods (%d edges)" % len(bb))
    ax.set_xlabel("time bin")
    ax.set_ylabel("signal")

    ax = axes[1, 1]
    ax.plot(t, z, color="k", lw=0.8)
    ax.axhline(B1_THR, color="tab:red", ls=":", lw=0.8)
    ax.axvline(t0, color="tab:red", ls="--", lw=0.8)
    for s in sst:
        ax.plot(s, z[s], "x", color="tab:red", ms=5)
    ax.set_title("SST score (spike at switch)")
    ax.set_xlabel("time bin")
    ax.set_ylabel("S(t)")

    fig.tight_layout()
    fig.savefig("fig1_complementarity.pdf")
    fig.savefig("fig1_complementarity.eps")
    print("saved fig1_complementarity.pdf/.eps")


def fig2_synthetic(n_trials=150):
    data = json.load(open("rednoise_results.json"))
    lv = data["E2_level"]
    fr = data["E3_frequency"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 3.2))

    betas = [1.0, 1.5, 2.0]
    colors = ["0.15", "0.5", "0.8"]
    for beta, col in zip(betas, colors):
        tau = [r["rise_tau"] for r in lv if r["beta"] == beta]
        sc = [r["sst_completeness"] for r in lv if r["beta"] == beta]
        bc = [r["bb_completeness"] for r in lv if r["beta"] == beta]
        ax1.errorbar(tau, bc, yerr=np.array([_ci_err(p, n_trials) for p in bc]).reshape(2, -1),
                     fmt="o-", color=col, lw=1.0, capsize=2, ms=3,
                     label=r"BB $\beta$=%.1f" % beta)
        ax1.errorbar(tau, sc, yerr=np.array([_ci_err(p, n_trials) for p in sc]).reshape(2, -1),
                     fmt="s--", color=col, lw=1.0, capsize=2, ms=3,
                     label=r"SST $\beta$=%.1f" % beta)
    ax1.set_xlabel("rise time $\\tau$ (bins)")
    ax1.set_ylabel("recovery completeness")
    ax1.set_ylim(0, 1.08)
    ax1.set_title("Level changes")
    ax1.legend(frameon=False)

    ratios = sorted(set(r["ratio"] for r in fr))
    for beta, col in zip(betas, colors):
        sp = [r["sst_precision"] for r in fr if r["beta"] == beta and r["A"] == 4.0]
        bp = [r["bb_precision"] for r in fr if r["beta"] == beta and r["A"] == 4.0]
        ax2.plot(ratios, sp, "s-", color=col, lw=1.0,
                 label=r"SST $\beta$=%.1f" % beta)
        ax2.plot(ratios, bp, "o--", color=col, lw=1.0,
                 label=r"BB $\beta$=%.1f" % beta)
    ax2.axhline(101 / 600, color="tab:red", ls=":", lw=1.0, label="chance")
    ax2.set_xlabel("frequency ratio $f_2/f_1$")
    ax2.set_ylabel("localisation precision")
    ax2.set_ylim(0, 0.8)
    ax2.set_title("Structural changes ($A=4$)")
    ax2.legend(frameon=False)

    fig.tight_layout()
    fig.savefig("fig2_synthetic.pdf")
    fig.savefig("fig2_synthetic.eps")
    print("saved fig2_synthetic.pdf/.eps")


def fig3_realdata(n_trials=200):
    data = json.load(open("E5_real.json"))
    amps = sorted(set(r["A"] for r in data))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 3.2))

    struct = [r for r in data if r["mode"] == "structural"]
    level = [r for r in data if r["mode"] == "level"]

    def plot_carrier(ax, rows, title):
        for src in sorted(set(r["source"] for r in rows)):
            rr = [r for r in rows if r["source"] == src]
            sc = [r["sst_completeness"] for r in rr]
            bc = [r["bb_completeness"] for r in rr]
            ax.errorbar(amps, sc,
                        yerr=np.array([_ci_err(p, n_trials) for p in sc]).reshape(2, -1),
                        fmt="s-", lw=1.0, capsize=2, ms=3,
                        label=src + " (SST)")
            ax.errorbar(amps, bc,
                        yerr=np.array([_ci_err(p, n_trials) for p in bc]).reshape(2, -1),
                        fmt="o--", lw=1.0, capsize=2, ms=3,
                        label=src + " (BB)")
        ax.set_xlabel("injected amplitude $A$")
        ax.set_ylabel("recovery completeness")
        ax.set_ylim(-0.05, 1.08)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=7)

    plot_carrier(ax1, struct, "Structural carriers (QPO on/off)")
    plot_carrier(ax2, level, "Level carriers (step)")

    fig.tight_layout()
    fig.savefig("fig3_realdata.pdf")
    fig.savefig("fig3_realdata.eps")
    print("saved fig3_realdata.pdf/.eps")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["all"]
    if "all" in which or "fig1" in which:
        fig1_demo()
    if "all" in which or "fig2" in which:
        fig2_synthetic()
    if "all" in which or "fig3" in which:
        fig3_realdata()
