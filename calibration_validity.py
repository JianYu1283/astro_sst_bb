"""
calibration_validity.py -- validity check of the matched-FAR calibration.

For beta in {1.0, 1.5, 2.0} on the f^-beta red-noise null (n=600, wsigma=0.3):
  * distribution of the SST peak score S_max over N_null nulls
  * distribution of the BB edge count over N_null nulls
  * achieved FAR (mean detections) vs the target FAR
  * convergence of the calibrated SST threshold tau with N_null

Outputs calibration_validity.json and calibration_validity.pdf.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sst_vs_bayesian_blocks import sst_score, _local_maxima, detect_bb
from sst_rednoise_injection import red_null, matched_calibrate, calibrate_sst

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.7,
    "font.family": "serif",
})


def validity(betas=(1.0, 1.5, 2.0), n=600, wsigma=0.3, n_null=500, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    out = []
    for beta in betas:
        null_fn = lambda: red_null(n, beta, wsigma, rng)
        c = matched_calibrate(t, null_fn, wsigma, target_far=1.0, n_null=30)
        sst_peaks, bb_counts = [], []
        for _ in range(n_null):
            x = null_fn()
            z = np.nan_to_num(sst_score(x), nan=0.0)
            sst_peaks.append(float(np.max(z)))
            bb_counts.append(len(detect_bb(t, x, c["sigma_bb"], p0=c["p0"])))
        row = dict(beta=beta, thr=float(c["thr"]), p0=float(c["p0"]),
                   far_bb=float(c["far_bb"]), far_sst=float(c["far_sst"]),
                   sst_peak_median=float(np.median(sst_peaks)),
                   sst_peak_p95=float(np.percentile(sst_peaks, 95)),
                   bb_count_mean=float(np.mean(bb_counts)),
                   sst_peaks=sst_peaks, bb_counts=bb_counts)
        out.append(row)
        print("beta=%.1f thr=%.2f p0=%.1e FAR_bb=%.2f FAR_sst=%.2f "
              "SSTpeak_med=%.2f SSTpeak_p95=%.2f BBcount_mean=%.2f"
              % (beta, c["thr"], c["p0"], c["far_bb"], c["far_sst"],
                 row["sst_peak_median"], row["sst_peak_p95"],
                 row["bb_count_mean"]))
    return out


def convergence(beta=1.5, n=600, wsigma=0.3, Ns=(100, 500, 1000), seed=1):
    rng = np.random.default_rng(seed)
    null_fn = lambda: red_null(n, beta, wsigma, rng)
    rows = []
    for N in Ns:
        thr, far = calibrate_sst(null_fn, target_far=2.0, n_null=N)
        rows.append(dict(N_null=N, thr=float(thr), far=float(far)))
        print("N_null=%d -> thr=%.3f far=%.3f" % (N, thr, far))
    return rows


def plot_validity(data):
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 3.6))
    colors = ["0.15", "0.5", "0.8"]
    for k, (row, col) in enumerate(zip(data, colors)):
        ax = axes[0, k]
        ax.hist(row["sst_peaks"], bins=40, color=col, alpha=0.7, density=True)
        ax.axvline(row["thr"], color="tab:red", ls="--", lw=1.0,
                   label=r"$\tau$=%.1f" % row["thr"])
        ax.set_title(r"$\beta$=%.1f" % row["beta"])
        ax.set_xlabel("SST peak score")
        if k == 0:
            ax.set_ylabel("density")
        ax.legend(frameon=False, fontsize=7)

        ax = axes[1, k]
        ax.hist(row["bb_counts"], bins=range(0, 12), color=col, alpha=0.7,
                density=True, align="left", rwidth=0.8)
        ax.set_xlabel("BB edge count")
        if k == 0:
            ax.set_ylabel("density")

    fig.tight_layout()
    fig.savefig("fig_calibration_validity.pdf")
    fig.savefig("fig_calibration_validity.eps")
    print("saved fig_calibration_validity.pdf/.eps")


if __name__ == "__main__":
    data = validity()
    conv = convergence()
    json.dump({"validity": [{k: v for k, v in r.items()
                             if k not in ("sst_peaks", "bb_counts")}
                            for r in data],
               "convergence": conv},
              open("calibration_validity.json", "w"), indent=2)
    plot_validity(data)
    print("saved calibration_validity.json")
