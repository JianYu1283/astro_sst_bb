"""
gap_sensitivity.py -- how missing bins (irregular sampling) degrade detection.

SST's Hankel matrices assume regular sampling.  Our scheme is to linearly
interpolate the measured flux onto the regular index grid before forming the
Hankel matrices.  To quantify the cost, we delete a fraction f in {0.0, 0.2,
0.4} of bins at random from beta=1.5 red-noise series, interpolate across the
gaps, recalibrate both detectors at matched FAR on gap-matched nulls, and
measure completeness / precision of a structural (A=4, f2/f1=2) and a level
(A=5, tau=30) change.

Outputs gap_sensitivity.json.
"""
import json
import numpy as np

from sst_vs_bayesian_blocks import sst_score, _local_maxima, detect_bb, inject_flare
from sst_rednoise_injection import red_null, freq_step, matched_calibrate, hit


def interp_gaps(x):
    """Linearly interpolate NaN bins onto the regular index grid."""
    n = len(x)
    idx = np.arange(n)
    valid = ~np.isnan(x)
    if valid.sum() == 0:
        return np.zeros(n)
    return np.interp(idx, idx[valid], x[valid])


def delete_bins(x, f, rng):
    x = np.array(x, dtype=float)
    if f <= 0:
        return x
    n_del = int(round(f * len(x)))
    x[rng.choice(len(x), size=n_del, replace=False)] = np.nan
    return x


def _run(name, t, x, c):
    if name == "sst":
        return _local_maxima(np.nan_to_num(sst_score(x), nan=0.0), c["thr"], 5)
    return detect_bb(t, x, c["sigma_bb"], p0=c["p0"])


def _calib(n, beta, wsigma, f, rng, t):
    null_fn = lambda: interp_gaps(delete_bins(red_null(n, beta, wsigma, rng),
                                              f, rng))
    sigma_bb = float(np.std(null_fn()))
    return matched_calibrate(t, null_fn, wsigma, target_far=1.0, n_null=30,
                             sigma_bb=sigma_bb)


def gap_sensitivity(n=600, beta=1.5, wsigma=0.3, n_trials=150,
                    fs=(0.0, 0.2, 0.4), seed=15):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    t0 = n // 2
    out = []
    for f in fs:
        c = _calib(n, beta, wsigma, f, rng, t)
        for mode, sig_fn in (
                ("structural", lambda base: base + freq_step(n, t0, 0.05, 0.10, 4.0)),
                ("level", lambda base: inject_flare(base, t0, 5.0, 30, 40.0))):
            acc = {"sst": [0, 0, 0], "bb": [0, 0, 0]}   # hits, ndet, nnear
            for _ in range(n_trials):
                base = red_null(n, beta, wsigma, rng)
                x = interp_gaps(delete_bins(sig_fn(base), f, rng))
                for name in ("sst", "bb"):
                    di = _run(name, t, x, c)
                    acc[name][0] += int(hit(di, t0, 50))
                    acc[name][1] += len(di)
                    acc[name][2] += int(np.sum(np.abs(di - t0) <= 50))
            row = dict(f=f, mode=mode,
                       sst_C=acc["sst"][0] / n_trials,
                       sst_P=acc["sst"][2] / max(acc["sst"][1], 1),
                       sst_N=acc["sst"][1] / n_trials,
                       bb_C=acc["bb"][0] / n_trials,
                       bb_P=acc["bb"][2] / max(acc["bb"][1], 1),
                       bb_N=acc["bb"][1] / n_trials,
                       thr=round(c["thr"], 2), p0=float(c["p0"]))
            out.append(row)
            print("f=%.1f %-10s: SST C=%.2f P=%.2f N=%.1f | BB C=%.2f P=%.2f "
                  "N=%.1f (thr=%.2f)"
                  % (f, mode, row["sst_C"], row["sst_P"], row["sst_N"],
                     row["bb_C"], row["bb_P"], row["bb_N"], c["thr"]))
    return out


if __name__ == "__main__":
    res = gap_sensitivity()
    json.dump(res, open("gap_sensitivity.json", "w"), indent=2)
    print("saved gap_sensitivity.json")
