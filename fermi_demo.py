"""
fermi_demo.py
=============

Run Singular Spectrum Transformation (SST) and Bayesian blocks (BB) on a real
Fermi-LAT light curve from the Fermi Light Curve Repository (LCR), and produce
the overlay figure that mirrors the synthetic complementarity demo.

Data source (public):
    https://fermi.gsfc.nasa.gov/ssc/data/access/lat/LightCurveRepository/
    queryDB.php?typeOfRequest=lightCurveData&source_name=...&cadence=...&...

    cadence in {daily, weekly, monthly}; flux_type in {photon, energy};
    index_type in {fixed, free}; ts_min = detection threshold (default 4).

    JSON keys: 'ts' (full [MET, TS] grid), 'flux' (detections [MET, flux]),
    'flux_upper_limits' ([MET, UL]), 'flux_error' ([MET, flux_lo, flux_hi] --
    the 1-sigma flux BOUNDS; symmetric error = (flux_hi - flux_lo)/2).

Analysis is done in log10(flux) because gamma-ray variability is multiplicative
(log-normal); a symmetric flux error sigma maps to dlog10(f) = sigma/(f ln10).

Author: Jian Yu
"""

import json
import os
import time
import urllib.request
import urllib.parse

import numpy as np

from sst_vs_bayesian_blocks import sst_score, detect_bb

LCR_URL = ("https://fermi.gsfc.nasa.gov/ssc/data/access/lat/"
           "LightCurveRepository/queryDB.php")

# Fermi Mission Elapsed Time (MET) epoch = 2001-01-01 00:00 UTC = MJD 51910.0
MET_EPOCH_MJD = 51910.0


def fetch_lcr(source, cadence="weekly", flux_type="photon",
              index_type="fixed", ts_min=4):
    """Return the raw LCR JSON dict for a 4FGL source (with retry/backoff)."""
    q = urllib.parse.quote(source)
    url = (LCR_URL + "?typeOfRequest=lightCurveData&source_name=%s"
           "&cadence=%s&flux_type=%s&index_type=%s&ts_min=%d"
           % (q, cadence, flux_type, index_type, ts_min))
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.loads(r.read().decode())
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def _cache_path(source, cadence):
    name = source.replace(" ", "_").replace("+", "p")
    return f"cache_{name}_{cadence}.npz"


def light_curve(source, cadence="weekly", log=True, use_cache=True):
    """
    Build a clean light curve from the LCR detections (cached locally).

    Returns (mjd, y, yerr):
      mjd  : observation time in MJD
      y    : log10(flux) if log=True else flux
      yerr : symmetric error (log-space if log=True); the LCR flux_error rows
             give [MET, flux_lo, flux_hi] (1-sigma BOUNDS), so error=(hi-lo)/2
    """
    path = _cache_path(source, cadence)
    if use_cache and os.path.exists(path):
        d = np.load(path)
        return d["mjd"], d["y"], d["yerr"]

    d = fetch_lcr(source, cadence)
    met = np.array([x[0] for x in d["flux"]], float)
    flux = np.array([x[1] for x in d["flux"]], float)

    # flux_error = [MET, flux_lo, flux_hi] (1-sigma BOUNDS, not error values)
    err_map = {int(e[0]): (e[1], e[2]) for e in d["flux_error"]}
    lo = np.array([err_map[int(m)][0] for m in met], float)
    hi = np.array([err_map[int(m)][1] for m in met], float)
    sig = (hi - lo) / 2.0

    mjd = MET_EPOCH_MJD + met / 86400.0
    order = np.argsort(mjd)
    mjd, flux, sig = mjd[order], flux[order], sig[order]

    if log:
        y = np.log10(flux)
        yerr = (sig / flux) / np.log(10.0)
    else:
        y, yerr = flux, sig

    if use_cache:
        np.savez(path, mjd=mjd, y=y, yerr=yerr)
    return mjd, y, yerr


def run(source, cadence="weekly", window=30, lag=15, embed=15, ncomp=3,
        p0=0.01, thr=5.0, log=True, save=None):
    """Run SST + BB on a source; return (mjd, y, yerr, z_sst, bb_idx) and plot."""
    mjd, y, yerr = light_curve(source, cadence, log=log)
    t = np.arange(len(y), dtype=float)

    z = sst_score(y, window=window, lag=lag, embed=embed, ncomp=ncomp)
    sigma = float(np.median(yerr))
    bb = detect_bb(t, y, sigma=sigma, p0=p0)

    n_det = len(bb)
    print(f"{source}: {len(y)} detections, MJD {mjd[0]:.1f}..{mjd[-1]:.1f}")
    print(f"  log-flux median={np.median(y):.2f}, sigma(median)={sigma:.3f}")
    print(f"  SST score peak = {np.nanmax(z):.1f} @ MJD {mjd[int(np.nanargmax(z))]:.1f}")
    print(f"  BB edges = {n_det}")

    _plot(source, mjd, y, yerr, z, bb, save)
    return mjd, y, yerr, z, bb


def _plot(source, mjd, y, yerr, z, bb, save=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                           gridspec_kw={"height_ratios": [2.5, 1]})

    ax[0].errorbar(mjd, y, yerr=yerr, fmt="o", ms=2, lw=0.7,
                   color="0.4", alpha=0.7)
    for i in bb:
        ax[0].axvline(mjd[i], color="b", alpha=0.4, lw=0.8)
    ax[0].set_ylabel("log10 flux (ph cm$^{-2}$ s$^{-1}$)")
    ax[0].set_title(f"{source} — Bayesian blocks edges (blue)")

    ax[1].plot(mjd, z, lw=0.7, color="k")
    ax[1].axhline(0, color="0.7", lw=0.5)
    ax[1].set_ylabel("SST score S(t)")
    ax[1].set_xlabel("MJD")

    fig.tight_layout()
    fname = save or (source.replace(" ", "_").replace("+", "p") + ".png")
    base = fname.rsplit(".", 1)[0]
    fig.savefig(base + ".eps")
    fig.savefig(base + ".pdf")
    print(f"  saved -> {base}.eps / .pdf")


def periodogram(source, cadence="weekly", min_period=100.0, max_period=3000.0):
    """Lomb-Scargle periodogram of the log-flux light curve.

    Returns (period, power, peak_period_days, peak_fap, fap01_level).
    """
    from astropy.timeseries import LombScargle
    mjd, y, yerr = light_curve(source, cadence)
    fmin, fmax = 1.0 / max_period, 1.0 / min_period
    ls = LombScargle(mjd, y, dy=yerr)
    freq, power = ls.autopower(minimum_frequency=fmin, maximum_frequency=fmax,
                               samples_per_peak=10)
    period = 1.0 / freq
    i = int(np.argmax(power))
    fap = ls.false_alarm_probability(power[i], minimum_frequency=fmin,
                                     maximum_frequency=fmax, method="baluev")
    fap01 = ls.false_alarm_level(0.01, minimum_frequency=fmin,
                                 maximum_frequency=fmax, method="baluev")
    return period, power, period[i], fap, fap01


def plot_periodogram(source, cadence="weekly", save=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    period, power, peak_p, fap, fap01 = periodogram(source, cadence)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(period, power, lw=0.7, color="k")
    ax.axhline(fap01, color="r", ls="--", lw=0.8, label="1% FAP (Baluev)")
    ax.axvline(peak_p, color="b", ls=":", lw=1, label="peak %.1f d" % peak_p)
    ax.set_xscale("log")
    ax.set_xlabel("period (days)")
    ax.set_ylabel("Lomb-Scargle power")
    ax.set_title("%s — peak %.1f d (%.2f yr), FAP=%.2g" %
                 (source, peak_p, peak_p / 365.25, fap))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fname = save or ("periodogram_" + source.replace(" ", "_").replace("+", "p") + ".png")
    base = fname.rsplit(".", 1)[0]
    fig.savefig(base + ".eps")
    fig.savefig(base + ".pdf")
    print("saved -> %s.eps / .pdf" % base)


def _timmer_konig(n, beta, rng):
    """Red-noise series of length n with PSD ~ f^-beta (Timmer & Konig 1995)."""
    freqs = np.fft.rfftfreq(n, d=1.0)              # 0 .. 0.5 cycles/sample
    psd = np.zeros_like(freqs)
    psd[1:] = freqs[1:] ** (-beta)
    ft = (rng.normal(0.0, 1.0, freqs.size)
          + 1j * rng.normal(0.0, 1.0, freqs.size)) * np.sqrt(psd / 2.0)
    ft[0] = 0.0                                    # zero mean
    x = np.fft.irfft(ft, n=n)
    x = x - x.mean()
    return x / (x.std() + 1e-12)


def rednoise_fap(source, cadence="weekly", n_sim=1000, min_period=100.0,
                 max_period=3000.0, beta=None, beta_fmax=0.005, seed=0):
    """Red-noise-aware FAP of the strongest Lomb-Scargle peak.

    Fits a power-law PSD slope beta (over frequencies < beta_fmax, i.e. long
    periods, where red noise dominates) if not supplied, then simulates n_sim
    red-noise light curves (Timmer-Konig 1995) with the observed sampling,
    signal variance, and white measurement noise, and returns the fraction
    whose maximum periodogram peak reaches the observed peak.
    """
    from astropy.timeseries import LombScargle
    mjd, y, yerr = light_curve(source, cadence)
    n = len(y)
    fmin, fmax = 1.0 / max_period, 1.0 / min_period

    ls = LombScargle(mjd, y, dy=yerr)
    freq, p_obs = ls.autopower(minimum_frequency=fmin, maximum_frequency=fmax,
                               samples_per_peak=10)
    p_obs_max = float(p_obs.max())

    if beta is None:
        mask = freq < beta_fmax
        b, _ = np.polyfit(np.log10(freq[mask]), np.log10(p_obs[mask]), 1)
        beta = float(-b)

    white_var = float(np.mean(yerr ** 2))
    sig_var = max(float(np.var(y)) - white_var, 1e-6)
    sig_std = np.sqrt(sig_var)
    ymean = float(np.mean(y))

    rng = np.random.default_rng(seed)
    maxima = np.empty(n_sim)
    for k in range(n_sim):
        x = _timmer_konig(n, beta, rng) * sig_std + ymean
        x = x + rng.normal(0.0, 1.0, n) * yerr
        p = LombScargle(mjd, x, dy=yerr).autopower(minimum_frequency=fmin,
                                                   maximum_frequency=fmax,
                                                   samples_per_peak=10)[1]
        maxima[k] = p.max()

    fap = float(np.mean(maxima >= p_obs_max))
    return p_obs_max, maxima, fap, beta


def plot_rednoise(source, cadence="weekly", n_sim=1000, seed=0, save=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p_obs, maxima, fap, beta = rednoise_fap(source, cadence=cadence,
                                            n_sim=n_sim, seed=seed)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(maxima, bins=50, color="0.75", edgecolor="k", lw=0.3, density=True)
    ax.axvline(p_obs, color="r", lw=1.5, label="observed peak (%.3f)" % p_obs)
    ax.set_xlabel("max Lomb-Scargle power (red-noise sims)")
    ax.set_ylabel("density")
    ax.set_title("%s: beta=%.2f, red-noise FAP=%.3g (n_sim=%d)" %
                 (source, beta, fap, n_sim))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fname = save or ("rednoise_" + source.replace(" ", "_").replace("+", "p") + ".png")
    base = fname.rsplit(".", 1)[0]
    fig.savefig(base + ".eps")
    fig.savefig(base + ".pdf")
    print("saved -> %s.eps / .pdf" % base)
    return fap, beta


def main():
    # 3C 454.3 = dramatic flares (level-change specialist's home turf)
    run("4FGL J2253.9+1609", cadence="weekly", save="fermi_3C454.3.png")
    # PG 1553+113 = claimed ~2.2-yr QPO blazar
    run("4FGL J1555.7+1111", cadence="weekly", save="fermi_PG1553.png")


if __name__ == "__main__":
    main()
