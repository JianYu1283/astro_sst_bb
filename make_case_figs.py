"""
make_case_figs.py -- case-study figures for the real-data injection-recovery.

  fig4_cases.pdf : two representative cases at matched FAR and A=2
     top    : PG 1553+113 (structural carrier) -- injected QPO on/off
     bottom : 3C 454.3     (level carrier)      -- injected level step

Left column: measured light curve (original + injected), SST detections and BB
edges marked, injected interval shaded.  Right column: the SST score S(t) with
the calibrated threshold tau.

Author: Jian Yu
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sst_vs_bayesian_blocks import sst_score, _local_maxima, detect_bb
from sst_rednoise_injection import (timmer_konig, matched_calibrate,
                                    qpo_onoff, level_step)

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.7,
    "font.family": "serif",
})


def _load(key):
    d = np.load(f"cache_{key}_weekly.npz")
    return d["mjd"], d["y"], d["yerr"]


def _case(key, mode, A, seed):
    mjd, y, yerr = _load(key)
    n = len(y)
    t = np.arange(n, dtype=float)
    sig_med = float(np.median(yerr))
    sig_y = float(np.std(y))
    sig_red = float(np.sqrt(max(sig_y ** 2 - sig_med ** 2, 1e-12)))
    ymean = float(np.mean(y))
    rng = np.random.default_rng(seed)

    null_fn = lambda: (timmer_konig(n, 1.5, rng) * sig_red
                       + rng.normal(0.0, sig_med, n) + ymean)
    c = matched_calibrate(t, null_fn, 0.0, target_far=1.0, n_null=30,
                          sigma_bb=sig_y)

    t0 = int(0.5 * n)
    if mode == "structural":
        sig = qpo_onoff(n, t0, t0 + 120, 0.05, A * sig_red)
    else:
        sig = level_step(n, t0, A * sig_red)
    yinj = y + sig

    sst = _local_maxima(np.nan_to_num(sst_score(yinj), nan=0.0), c["thr"], 5)
    bb = detect_bb(t, yinj, c["sigma_bb"], p0=c["p0"])
    z = sst_score(yinj)
    return t, y, yinj, t0, sst, bb, z, c


def plot():
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.0))

    cases = [("PG 1553+113", "4FGL_J1555.7p1111", "structural",
              "(a) PG 1553+113: injected QPO on/off ($A=2$)"),
             ("3C 454.3", "4FGL_J2253.9p1609", "level",
              "(c) 3C 454.3: injected level step ($A=2$)")]

    for i, (label, key, mode, title) in enumerate(cases):
        t, y, yinj, t0, sst, bb, z, c = _case(key, mode, 2.0, seed=20 + i)

        ax = axes[i, 0]
        ax.plot(t, y, color="0.70", lw=0.6, label="measured")
        ax.plot(t, yinj, color="k", lw=0.8, label="injected")
        ax.axvspan(t0, t0 + (120 if mode == "structural" else 40),
                   color="tab:red", alpha=0.10)
        ax.axvline(t0, color="tab:red", ls="--", lw=0.8)
        for e in bb:
            ax.axvline(e, color="tab:blue", alpha=0.7, lw=0.7)
        for s in sst:
            ax.plot(s, yinj[s], "x", color="tab:red", ms=5, mew=1.0)
        ax.set_title(title, fontsize=8.5)
        ax.set_ylabel(r"$\log_{10}$ flux")
        if i == 0:
            ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=6.5)

        ax = axes[i, 1]
        ax.plot(t, np.nan_to_num(z, nan=0.0), color="k", lw=0.8)
        ax.axhline(c["thr"], color="tab:red", ls=":", lw=0.8,
                   label=r"$\tau$=%.1f" % c["thr"])
        ax.axvline(t0, color="tab:red", ls="--", lw=0.8)
        for s in sst:
            ax.plot(s, z[s], "x", color="tab:red", ms=5)
        ax.set_title("(b) SST score $S(t)$" if i == 0 else "(d) SST score $S(t)$",
                     fontsize=8.5)
        ax.set_ylabel("SST score $S(t)$")
        ax.set_ylim(0, max(1.2 * c["thr"], 1.15 * np.nanmax(z)))
        ax.legend(frameon=False, fontsize=7)

    axes[1, 0].set_xlabel("time bin")
    axes[1, 1].set_xlabel("time bin")
    fig.tight_layout()
    fig.savefig("fig4_cases.pdf")
    fig.savefig("fig4_cases.eps")
    print("saved fig4_cases.pdf/.eps")


if __name__ == "__main__":
    plot()
