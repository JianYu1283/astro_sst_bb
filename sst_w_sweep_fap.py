"""
sst_w_sweep_fap.py -- does a physically-motivated window reveal a significant
structural change in the real sources?

Sweeps the SST window W (with lag = embed = W//2, r = 3) over {30, 60, 100} --
spanning the weekly cadence up to the year-scale QPO timescale -- recomputing,
at each W, the matched-FAR threshold and the FAP of the strongest observed peak
on the source-matched red-noise null (beta=1.5).  Each per-W FAP is a valid
p-value; the look-elsewhere-corrected FAP is Bonferroni (N_W * min FAP).

Outputs sst_w_sweep_fap.json.
"""
import json
import numpy as np

from sst_vs_bayesian_blocks import sst_score, _local_maxima
from sst_rednoise_injection import timmer_konig, calibrate_sst

NAMES = {"4FGL_J1555.7p1111": "PG 1553+113",
         "4FGL_J0854.8p2006": "OJ 287",
         "4FGL_J2253.9p1609": "3C 454.3",
         "4FGL_J2232.6p1143": "CTA 102"}
WS = (30, 60, 100)
BETA = 1.5
N_NULL = 200


def load(key):
    d = np.load("cache_%s_weekly.npz" % key)
    return d["mjd"], d["y"], d["yerr"]


def sweep(n_null=N_NULL, seed=70):
    out = []
    for key, src in NAMES.items():
        mjd, y, yerr = load(key)
        n = len(y)
        sig_med = float(np.median(yerr))
        sig_y = float(np.std(y))
        sig_red = float(np.sqrt(max(sig_y ** 2 - sig_med ** 2, 1e-12)))
        ymean = float(np.mean(y))
        rng = np.random.default_rng(seed)
        null_fn = lambda: (timmer_konig(n, BETA, rng) * sig_red
                           + rng.normal(0.0, sig_med, n) + ymean)
        per_W = []
        for W in WS:
            kw = dict(window=W, lag=W // 2, embed=W // 2, ncomp=3)
            z_obs = np.nan_to_num(sst_score(y, **kw), nan=0.0)
            thr, far = calibrate_sst(null_fn, target_far=1.0, n_null=30,
                                     sst_kw=kw)
            smax_obs = float(np.max(z_obs))
            smax_null = np.array([np.max(np.nan_to_num(sst_score(null_fn(), **kw),
                                                       nan=0.0))
                                  for _ in range(n_null)])
            fap = float(np.mean(smax_null >= smax_obs))
            n_peaks = int(len(_local_maxima(z_obs, thr, 5)))
            per_W.append(dict(W=W, thr=round(float(thr), 2),
                              Smax=round(smax_obs, 2), FAP=round(fap, 3),
                              n_peaks=n_peaks))
            print("%s W=%3d: Smax=%.2f thr=%.2f FAP=%.3f n_peaks=%d"
                  % (src, W, smax_obs, thr, fap, n_peaks))
        min_fap = min(r["FAP"] for r in per_W)
        bonf = round(min(1.0, len(WS) * min_fap), 3)
        out.append(dict(source=src, per_W=per_W,
                        min_FAP=min_fap, bonferroni_FAP=bonf))
        print("  -> min FAP=%.3f  Bonferroni(×%d)=%.3f" % (min_fap, len(WS), bonf))
    return out


if __name__ == "__main__":
    json.dump(sweep(), open("sst_w_sweep_fap.json", "w"), indent=2)
    print("saved sst_w_sweep_fap.json")
