"""
asymmetric_errors.py -- robustness to asymmetric (non-Gaussian) measurement error.

Replaces the Gaussian measurement noise with a zero-mean two-piece normal whose
positive and negative widths differ (sigma_hi = (1+asym) sigma, sigma_lo =
(1-asym) sigma), matching the asymmetric +sigma/-sigma errors of the Fermi-LAT
Light Curve Repository.  At matched FAR (beta=1.5) we report completeness /
precision of the structural (A=4) and level (A=5, tau=30) changes and compare to
the symmetric-Gaussian baseline.

Outputs asymmetric_errors.json.
"""
import json
import numpy as np

from sst_vs_bayesian_blocks import sst_score, _local_maxima, detect_bb, inject_flare
from sst_rednoise_injection import timmer_konig, freq_step, matched_calibrate, hit


def asym_noise(n, sigma, asym, rng):
    delta = rng.normal(0.0, 1.0, n)
    s = np.where(delta >= 0, sigma * (1 + asym), sigma * (1 - asym))
    e = s * delta
    e -= e.mean()
    return e * (sigma / (e.std() + 1e-12))


def red_null_asym(n, beta, sigma, asym, rng):
    return timmer_konig(n, beta, rng) + asym_noise(n, sigma, asym, rng)


def _run(name, t, x, c):
    if name == "sst":
        return _local_maxima(np.nan_to_num(sst_score(x), nan=0.0), c["thr"], 5)
    return detect_bb(t, x, c["sigma_bb"], p0=c["p0"])


def run(n=600, beta=1.5, sigma=0.3, asyms=(0.0, 0.3), n_trials=150, seed=60):
    t = np.arange(n, dtype=float)
    t0 = n // 2
    out = {}
    for asym in asyms:
        rng = np.random.default_rng(seed)
        null_fn = lambda: red_null_asym(n, beta, sigma, asym, rng)
        sigma_bb = float(np.std(null_fn()))
        c = matched_calibrate(t, null_fn, sigma, target_far=1.0, n_null=30,
                              sigma_bb=sigma_bb)
        out[asym] = {}
        for mode, sig_fn in (
                ("structural", lambda base: base + freq_step(n, t0, 0.05, 0.10, 4.0)),
                ("level", lambda base: inject_flare(base, t0, 5.0, 30, 40.0))):
            acc = {"sst": [0, 0, 0], "bb": [0, 0, 0]}
            for _ in range(n_trials):
                x = sig_fn(red_null_asym(n, beta, sigma, asym, rng))
                for name in ("sst", "bb"):
                    di = _run(name, t, x, c)
                    acc[name][0] += int(hit(di, t0, 50))
                    acc[name][1] += len(di)
                    acc[name][2] += int(np.sum(np.abs(di - t0) <= 50))
            out[asym][mode] = dict(
                sst_C=round(acc["sst"][0] / n_trials, 2),
                sst_P=round(acc["sst"][2] / max(acc["sst"][1], 1), 2),
                bb_C=round(acc["bb"][0] / n_trials, 2),
                bb_P=round(acc["bb"][2] / max(acc["bb"][1], 1), 2),
                thr=round(c["thr"], 2), p0=float(c["p0"]))
            print("asym=%.1f %-10s: SST C=%.2f P=%.2f | BB C=%.2f P=%.2f (thr=%.2f)"
                  % (asym, mode, out[asym][mode]["sst_C"], out[asym][mode]["sst_P"],
                     out[asym][mode]["bb_C"], out[asym][mode]["bb_P"], c["thr"]))
    return out


if __name__ == "__main__":
    json.dump(run(), open("asymmetric_errors.json", "w"), indent=2)
    print("saved asymmetric_errors.json")
