"""
fit_beta_fap.py -- fit each source's red-noise slope beta from its periodogram,
then recompute the SST-peak FAP at that measured beta.

Lomb-Scargle periodogram of the (mjd, y) light curve is fit with a power law
P(f) ~ f^-beta over the low-frequency (red-noise-dominated) range, giving a
data-driven slope per source.  The FAP of the strongest SST peak is then
recomputed on a source-matched null generated with the FITTED beta (not an
assumed 1.0/1.5), answering whether automatic red-noise detection changes the
significance conclusion.

Outputs fit_beta_fap.json.
"""
import json
import numpy as np
from astropy.timeseries import LombScargle

from sst_vs_bayesian_blocks import sst_score, _local_maxima
from sst_rednoise_injection import timmer_konig, calibrate_sst

NAMES = {"4FGL_J1555.7p1111": "PG 1553+113",
         "4FGL_J0854.8p2006": "OJ 287",
         "4FGL_J2253.9p1609": "3C 454.3",
         "4FGL_J2232.6p1143": "CTA 102"}


def load(key):
    d = np.load("cache_%s_weekly.npz" % key)
    return d["mjd"], d["y"], d["yerr"]


def fit_beta(mjd, y):
    ls = LombScargle(mjd, y)
    fmin = 1.0 / (mjd.max() - mjd.min())
    fmax = 0.5 / np.median(np.diff(mjd))       # ~weekly Nyquist
    # fit the low-frequency (red-noise-dominated) decade, avoiding the white floor
    freq = np.logspace(np.log10(fmin * 2), np.log10(fmax / 8), 40)
    power = ls.power(freq)
    m = power > 0
    beta = -np.polyfit(np.log10(freq[m]), np.log10(power[m]), 1)[0]
    return float(beta)


def run(n_null=300, seed=80):
    out = []
    for key, src in NAMES.items():
        mjd, y, yerr = load(key)
        n = len(y)
        sig_med = float(np.median(yerr))
        sig_y = float(np.std(y))
        sig_red = float(np.sqrt(max(sig_y ** 2 - sig_med ** 2, 1e-12)))
        ymean = float(np.mean(y))
        beta = fit_beta(mjd, y)
        rng = np.random.default_rng(seed)
        null_fn = lambda: (timmer_konig(n, beta, rng) * sig_red
                           + rng.normal(0.0, sig_med, n) + ymean)
        z_obs = np.nan_to_num(sst_score(y), nan=0.0)
        thr, far = calibrate_sst(null_fn, target_far=1.0, n_null=30)
        smax_obs = float(np.max(z_obs))
        smax_null = np.array([np.max(np.nan_to_num(sst_score(null_fn()), nan=0.0))
                              for _ in range(n_null)])
        fap = float(np.mean(smax_null >= smax_obs))
        n_peaks = int(len(_local_maxima(z_obs, thr, 5)))
        out.append(dict(source=src, beta=round(beta, 2),
                        thr=round(float(thr), 2), Smax=round(smax_obs, 2),
                        FAP=round(fap, 3), n_peaks=n_peaks))
        print("%s: beta=%.2f  Smax=%.2f thr=%.2f FAP=%.3f n_peaks=%d"
              % (src, beta, smax_obs, thr, fap, n_peaks))
    return out


if __name__ == "__main__":
    json.dump(run(), open("fit_beta_fap.json", "w"), indent=2)
    print("saved fit_beta_fap.json")
