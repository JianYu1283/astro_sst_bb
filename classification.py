"""
classification.py -- can a change-point edge count distinguish variability type?

Generate two matched populations on the SAME red-noise background (beta=1.5,
sigma_w=0.3, N=600): "flare sources" (red noise + a strong level flare) and
"QPO sources" (red noise + a persistent sinusoid).  At matched FAR, measure the
BB edge count and SST detection count for each, and test whether a scalar
criterion (BB edge count) separates the two populations (ROC AUC).

The SNR, sampling, and error model are identical across the two populations, so
any separation is attributable to the injected signal TYPE, not to those
confounds.

Outputs classification.json.
"""
import json
import numpy as np

from sst_vs_bayesian_blocks import sst_score, _local_maxima, detect_bb, inject_flare
from sst_rednoise_injection import red_null, matched_calibrate


def auc(a, b):
    """ROC AUC of class-0 scores a vs class-1 scores b: P(b > a) + 0.5 P(=)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    total = 0.0
    for x in a:
        total += np.mean(b > x) + 0.5 * np.mean(b == x)
    return total / len(a)


def classify(n=600, beta=1.5, wsigma=0.3, n_real=200, seed=40):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    t0 = n // 2
    f = 0.05
    c = matched_calibrate(t, lambda: red_null(n, beta, wsigma, rng), wsigma,
                          target_far=1.0, n_null=30)

    def run(x):
        sst = _local_maxima(np.nan_to_num(sst_score(x), nan=0.0), c["thr"], 5)
        bb = detect_bb(t, x, c["sigma_bb"], p0=c["p0"])
        return len(sst), len(bb)

    flare_bb, flare_sst, qpo_bb, qpo_sst = [], [], [], []
    for _ in range(n_real):
        xf = inject_flare(red_null(n, beta, wsigma, rng), t0, 5.0, 10, 40.0)
        ns, nb = run(xf)
        flare_sst.append(ns)
        flare_bb.append(nb)

        xq = red_null(n, beta, wsigma, rng) + 4.0 * np.sin(2 * np.pi * f * np.arange(n))
        ns, nb = run(xq)
        qpo_sst.append(ns)
        qpo_bb.append(nb)

    flare_bb = np.array(flare_bb); qpo_bb = np.array(qpo_bb)
    flare_sst = np.array(flare_sst); qpo_sst = np.array(qpo_sst)

    out = dict(
        flare_bb_mean=round(float(flare_bb.mean()), 2),
        qpo_bb_mean=round(float(qpo_bb.mean()), 2),
        flare_sst_mean=round(float(flare_sst.mean()), 2),
        qpo_sst_mean=round(float(qpo_sst.mean()), 2),
        flare_bb_std=round(float(flare_bb.std()), 2),
        qpo_bb_std=round(float(qpo_bb.std()), 2),
        auc_bb=round(auc(flare_bb, qpo_bb), 3),
        auc_sst=round(auc(flare_sst, qpo_sst), 3),
        thr=round(c["thr"], 2), p0=float(c["p0"]),
    )
    print("flare: BB=%.2f+-%.2f SST=%.2f | QPO: BB=%.2f+-%.2f SST=%.2f | "
          "AUC(BB)=%.3f AUC(SST)=%.3f"
          % (out["flare_bb_mean"], out["flare_bb_std"], out["flare_sst_mean"],
             out["qpo_bb_mean"], out["qpo_bb_std"], out["qpo_sst_mean"],
             out["auc_bb"], out["auc_sst"]))
    return out


if __name__ == "__main__":
    json.dump(classify(), open("classification.json", "w"), indent=2)
    print("saved classification.json")
