"""
drifting_qpo.py -- onset detection for a drifting, quasi-periodic signal.

Replaces the pure on/off sinusoid in the finite-coherence QPO test with a QPO
whose frequency performs a random walk (finite coherence + frequency drift +
phase noise).  At matched FAR (beta=1.5) we report SST/BB completeness of the
onset for A in {2,4}, for both the pure sinusoid and the drifting QPO.

Outputs drifting_qpo.json.
"""
import json
import numpy as np

from sst_vs_bayesian_blocks import sst_score, _local_maxima, detect_bb
from sst_rednoise_injection import red_null, qpo_onoff, matched_calibrate, hit


def drifting_qpo(n, t_on, t_off, f0, A, rng, sigma_f=0.001):
    t = np.arange(n, dtype=float)
    env = np.where((t >= t_on) & (t < t_off), 1.0, 0.0)
    f = f0 + np.cumsum(rng.normal(0.0, sigma_f, n))
    ph = 2.0 * np.pi * np.cumsum(f)
    return A * env * np.sin(ph)


def run(n=600, beta=1.5, wsigma=0.3, n_trials=150, amps=(2.0, 4.0), seed=50,
        t_on=200, t_off=400, f0=0.05):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    c = matched_calibrate(t, lambda: red_null(n, beta, wsigma, rng), wsigma,
                          target_far=1.0, n_null=30)
    out = {}
    for model in ("pure", "drift"):
        out[model] = {}
        for A in amps:
            res = {"sst": 0, "bb": 0}
            for _ in range(n_trials):
                base = red_null(n, beta, wsigma, rng)
                if model == "pure":
                    sig = qpo_onoff(n, t_on, t_off, f0, A)
                else:
                    sig = drifting_qpo(n, t_on, t_off, f0, A, rng)
                x = base + sig
                di_sst = _local_maxima(np.nan_to_num(sst_score(x), nan=0.0),
                                       c["thr"], 5)
                di_bb = detect_bb(t, x, c["sigma_bb"], p0=c["p0"])
                res["sst"] += int(hit(di_sst, t_on, 50))
                res["bb"] += int(hit(di_bb, t_on, 50))
            out[model][A] = dict(sst_C=round(res["sst"] / n_trials, 2),
                                 bb_C=round(res["bb"] / n_trials, 2))
            print("%-5s A=%.1f: SST_C=%.2f  BB_C=%.2f"
                  % (model, A, out[model][A]["sst_C"], out[model][A]["bb_C"]))
    return out


if __name__ == "__main__":
    json.dump(run(), open("drifting_qpo.json", "w"), indent=2)
    print("saved drifting_qpo.json")
