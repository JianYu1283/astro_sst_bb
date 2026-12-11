"""
per_source_fap.py -- per-source significance of the SST peaks in the real
Fermi-LAT light curves.

For each of the four sources we (i) compute the SST score on the measured light
curve and record its local-maximum peaks above the matched-FAR threshold, and
(ii) build a source-matched red-noise null (intrinsic scatter + median error, as
in the E5 injection--recovery) at beta in {1.0, 1.5} and estimate the
false-alarm probability (FAP) of each observed peak as the fraction of null
series whose peak SST score exceeds it.

Outputs per_source_fap.json.
"""
import json
import numpy as np

from sst_vs_bayesian_blocks import sst_score, _local_maxima
from sst_rednoise_injection import timmer_konig, calibrate_sst

NAMES = {"4FGL_J1555.7p1111": "PG 1553+113",
         "4FGL_J0854.8p2006": "OJ 287",
         "4FGL_J2253.9p1609": "3C 454.3",
         "4FGL_J2232.6p1143": "CTA 102"}


def load(key):
    d = np.load("cache_%s_weekly.npz" % key)
    return d["mjd"], d["y"], d["yerr"]


def per_source_fap(betas=(1.0, 1.5), n_null=500, seed=30):
    out = []
    for key, src in NAMES.items():
        mjd, y, yerr = load(key)
        n = len(y)
        sig_med = float(np.median(yerr))
        sig_y = float(np.std(y))
        sig_red = float(np.sqrt(max(sig_y ** 2 - sig_med ** 2, 1e-12)))
        ymean = float(np.mean(y))
        z_obs = np.nan_to_num(sst_score(y), nan=0.0)
        row = dict(source=src, n=n, sig_red=round(sig_red, 3),
                   sig_med=round(sig_med, 4),
                   Smax_obs=round(float(np.max(z_obs)), 2))
        for beta in betas:
            rng = np.random.default_rng(seed)
            null_fn = lambda: (timmer_konig(n, beta, rng) * sig_red
                               + rng.normal(0.0, sig_med, n) + ymean)
            thr, far = calibrate_sst(null_fn, target_far=1.0, n_null=30)
            peaks = _local_maxima(z_obs, thr, 5)
            smax_null = np.array([np.max(np.nan_to_num(sst_score(null_fn()),
                                                       nan=0.0))
                                  for _ in range(n_null)])
            fap_smax = float(np.mean(smax_null >= row["Smax_obs"]))
            fap_peaks = [round(float(np.mean(smax_null >= z_obs[p])), 3)
                         for p in peaks]
            row["beta_%g" % beta] = dict(thr=round(float(thr), 2),
                                         n_peaks=int(len(peaks)),
                                         fap_Smax=round(fap_smax, 3),
                                         fap_peaks=fap_peaks)
            print("%s beta=%.1f: Smax=%.2f thr=%.2f n_peaks=%d fap_Smax=%.3f"
                  % (src, beta, row["Smax_obs"], thr, len(peaks), fap_smax))
        out.append(row)
    return out


if __name__ == "__main__":
    res = per_source_fap()
    json.dump(res, open("per_source_fap.json", "w"), indent=2)
    print("saved per_source_fap.json")
