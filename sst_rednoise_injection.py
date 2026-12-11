"""
sst_rednoise_injection.py
=========================

Matched-FAR, red-noise calibration + injection-recovery suite for the revision:

  "Singular Spectrum Transformation and Bayesian blocks for gamma-ray light
   curves: complementary change-point detection under red noise"

The paper's methodological core is the matched-FAR protocol:

  (1) generate N_null red-noise nulls (Timmer--Koenig f^-beta + white noise);
  (2) calibrate the BB false-alarm prior p0 to a target FAR, then calibrate the
      SST peak threshold to the SAME achieved FAR (matched FAR, not a
      threshold of convenience);
  (3) inject a KNOWN change into fresh red-noise series, run both detectors at
      their matched-FAR settings, and report completeness / precision.

Noise model.  The red-noise null has unit-variance red noise plus white
measurement noise of std `wsigma`.  For BB, which detects LEVEL changes, the
red-noise level wander is part of the null, so BB's per-point sigma is the
null's TOTAL scatter  sigma_bb = sqrt(1 + wsigma^2).  This is what makes BB's
FAR controllable on a red-noise null; passing only the measurement noise makes
BB treat the red noise as signal and flood with edges.  SST is self-normalising
and is calibrated directly on the null.

Calibrations are cached per (beta, n, wsigma).

Author: Jian Yu
"""

import json
import numpy as np

from sst_vs_bayesian_blocks import sst_score, _local_maxima, detect_bb, inject_flare


# ---------------------------------------------------------------------------
# red-noise background
# ---------------------------------------------------------------------------
def timmer_konig(n, beta, rng):
    """Unit-variance red-noise series, PSD ~ f^-beta (Timmer & Konig 1995)."""
    freqs = np.fft.rfftfreq(n, d=1.0)
    psd = np.zeros_like(freqs)
    psd[1:] = freqs[1:] ** (-beta)
    ft = (rng.normal(0.0, 1.0, freqs.size)
          + 1j * rng.normal(0.0, 1.0, freqs.size)) * np.sqrt(psd / 2.0)
    ft[0] = 0.0
    x = np.fft.irfft(ft, n=n)
    x -= x.mean()
    return x / (x.std() + 1e-12)


def red_null(n, beta, wsigma, rng):
    """Red noise (unit variance) + white measurement noise of std wsigma."""
    return timmer_konig(n, beta, rng) + rng.normal(0.0, wsigma, n)


# ---------------------------------------------------------------------------
# injected signals
# ---------------------------------------------------------------------------
def level_step(n, t0, A):
    t = np.arange(n, dtype=float)
    return np.where(t >= t0, A, 0.0)


def freq_step(n, t0, f1, f2, A):
    """Phase-continuous sinusoid that switches f1 -> f2 at t0 (no level change)."""
    t = np.arange(n, dtype=float)
    inst = np.where(t < t0, f1, f2)
    ph = 2.0 * np.pi * np.cumsum(inst)
    return A * np.sin(ph)


def qpo_onoff(n, t_on, t_off, f, A):
    """Finite-duration (on/off) sinusoid: structural changes at t_on and t_off."""
    t = np.arange(n, dtype=float)
    env = np.where((t >= t_on) & (t < t_off), 1.0, 0.0)
    return A * env * np.sin(2.0 * np.pi * f * t)


# ---------------------------------------------------------------------------
# matched-FAR calibration
# ---------------------------------------------------------------------------
def calibrate_sst(null_fn, target_far, n_null=30, min_sep=5, lo=0.0, hi=100.0,
                  sst_kw=None):
    sst_kw = sst_kw or dict(window=30, lag=15, embed=15, ncomp=3)
    zs = [np.nan_to_num(sst_score(null_fn(), **sst_kw), nan=0.0)
          for _ in range(n_null)]
    best_thr, best_far, best_err = None, None, np.inf
    for thr in np.linspace(lo, hi, 500):
        far = np.mean([len(_local_maxima(z, thr, min_sep)) for z in zs])
        if abs(far - target_far) < best_err:
            best_err, best_thr, best_far = abs(far - target_far), thr, far
    return best_thr, best_far


def calibrate_bb(t, null_fn, sigma_bb, target_far, n_null=30):
    best_p0, best_far, best_err = None, None, np.inf
    for p0 in np.logspace(-12, 0, 40):
        far = np.mean([len(detect_bb(t, null_fn(), sigma_bb, p0=p0))
                       for _ in range(n_null)])
        if abs(far - target_far) < best_err:
            best_err, best_p0, best_far = abs(far - target_far), p0, far
    return best_p0, best_far


def matched_calibrate(t, null_fn, wsigma, target_far=1.0, n_null=30,
                      sigma_bb=None):
    """Calibrate BB first, then SST to the SAME achieved FAR (matched FAR).

    sigma_bb is BB's per-point noise on the null: the null's total scatter
    (red noise + measurement noise), so that red-noise level wander counts as
    noise rather than signal.  Defaults to sqrt(1 + wsigma^2) for the
    unit-variance synthetic null.
    """
    if sigma_bb is None:
        sigma_bb = float(np.sqrt(1.0 + wsigma ** 2))
    p0, far_bb = calibrate_bb(t, null_fn, sigma_bb, target_far, n_null)
    thr, far_sst = calibrate_sst(null_fn, far_bb, n_null=n_null)
    return dict(p0=float(p0), thr=float(thr), far_bb=float(far_bb),
                far_sst=float(far_sst), sigma_bb=float(sigma_bb))


def get_calibration(beta, n, wsigma, rng, cache, target_far=1.0, n_null=30):
    key = (beta, n, wsigma)
    if key not in cache:
        t = np.arange(n, dtype=float)
        null_fn = lambda: red_null(n, beta, wsigma, rng)
        cache[key] = matched_calibrate(t, null_fn, wsigma,
                                       target_far=target_far, n_null=n_null)
    return cache[key]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def hit(det_idx, t0, tol):
    return bool(np.any(np.abs(det_idx - t0) <= tol))


# ---------------------------------------------------------------------------
# E1: matched-FAR calibration vs beta
# ---------------------------------------------------------------------------
def experiment_E1(betas=(1.0, 1.5, 2.0), n=600, wsigma=0.3, n_null=30, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    out = []
    for beta in betas:
        null_fn = lambda: red_null(n, beta, wsigma, rng)
        c = matched_calibrate(t, null_fn, wsigma, target_far=1.0, n_null=n_null)
        c["beta"] = beta
        out.append(c)
        print(f"E1 beta={beta:.1f}: BB p0={c['p0']:.2e} (FAR={c['far_bb']:.2f}), "
              f"SST thr={c['thr']:.2f} (FAR={c['far_sst']:.2f})")
    return out


# ---------------------------------------------------------------------------
# E2: level-change (flare) injection-recovery under red noise
# ---------------------------------------------------------------------------
def experiment_E2(betas=(1.0, 1.5, 2.0), rise_taus=(0, 10, 30), n=600,
                  wsigma=0.3, A=5.0, decay=40, n_trials=150, tol=50,
                  n_null=30, seed=1, cache=None):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    t0 = n // 2
    cache = cache if cache is not None else {}
    out = []
    for beta in betas:
        c = get_calibration(beta, n, wsigma, rng, cache, n_null=n_null)
        for tau in rise_taus:
            row = {"beta": beta, "rise_tau": tau}
            for name in ("sst", "bb"):
                hits = 0
                for _ in range(n_trials):
                    x = red_null(n, beta, wsigma, rng)
                    xf = inject_flare(x, t0, A, tau, decay)
                    if name == "sst":
                        di = _local_maxima(
                            np.nan_to_num(sst_score(xf), nan=0.0), c["thr"], 5)
                    else:
                        di = detect_bb(t, xf, c["sigma_bb"], p0=c["p0"])
                    hits += int(hit(di, t0, tol))
                row[f"{name}_completeness"] = hits / n_trials
            out.append(row)
            print(f"E2 beta={beta:.1f} tau={tau:>2}: SST_C={row['sst_completeness']:.2f} "
                  f"BB_C={row['bb_completeness']:.2f}")
    return out


# ---------------------------------------------------------------------------
# E3: structural (frequency-step) injection-recovery under red noise
# ---------------------------------------------------------------------------
def experiment_E3(betas=(1.0, 1.5, 2.0), ratios=(1.5, 2.0, 3.0),
                  amps=(1.0, 2.0, 4.0), n=600, f1=0.05, wsigma=0.3,
                  n_trials=150, tol=50, n_null=30, seed=2, cache=None):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    t0 = n // 2
    cache = cache if cache is not None else {}
    out = []
    for beta in betas:
        c = get_calibration(beta, n, wsigma, rng, cache, n_null=n_null)
        for ratio in ratios:
            f2 = f1 * ratio
            for A in amps:
                row = {"beta": beta, "ratio": ratio, "A": A}
                for name in ("sst", "bb"):
                    hits = 0
                    n_det = 0
                    n_near = 0
                    for _ in range(n_trials):
                        x = red_null(n, beta, wsigma, rng) + freq_step(n, t0, f1, f2, A)
                        if name == "sst":
                            di = _local_maxima(
                                np.nan_to_num(sst_score(x), nan=0.0), c["thr"], 5)
                        else:
                            di = detect_bb(t, x, c["sigma_bb"], p0=c["p0"])
                        hits += int(hit(di, t0, tol))
                        n_det += len(di)
                        n_near += int(np.sum(np.abs(di - t0) <= tol))
                    row[f"{name}_completeness"] = hits / n_trials
                    row[f"{name}_precision"] = n_near / max(n_det, 1)
                    row[f"{name}_n_detections"] = n_det / n_trials
                out.append(row)
                print(f"E3 beta={beta:.1f} ratio={ratio:.1f} A={A:.1f}: "
                      f"SST_C={row['sst_completeness']:.2f} "
                      f"BB_C={row['bb_completeness']:.2f} "
                      f"SST_prec={row['sst_precision']:.2f} "
                      f"BB_prec={row['bb_precision']:.2f}")
    return out


# ---------------------------------------------------------------------------
# E4: finite-coherence QPO (on/off) injection-recovery
# ---------------------------------------------------------------------------
def experiment_E4(betas=(1.0, 1.5, 2.0), amps=(1.0, 2.0, 4.0), n=600,
                  f=0.05, t_on=200, t_off=400, wsigma=0.3, n_trials=150,
                  tol=50, n_null=30, seed=3, cache=None):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    cache = cache if cache is not None else {}
    out = []
    for beta in betas:
        c = get_calibration(beta, n, wsigma, rng, cache, n_null=n_null)
        for A in amps:
            row = {"beta": beta, "A": A}
            for name in ("sst", "bb"):
                hits = 0
                for _ in range(n_trials):
                    x = red_null(n, beta, wsigma, rng) + qpo_onoff(n, t_on, t_off, f, A)
                    if name == "sst":
                        di = _local_maxima(
                            np.nan_to_num(sst_score(x), nan=0.0), c["thr"], 5)
                    else:
                        di = detect_bb(t, x, c["sigma_bb"], p0=c["p0"])
                    hits += int(hit(di, t_on, tol))
                row[f"{name}_completeness"] = hits / n_trials
            out.append(row)
            print(f"E4 beta={beta:.1f} A={A:.1f}: SST_C={row['sst_completeness']:.2f} "
                  f"BB_C={row['bb_completeness']:.2f}")
    return out


# ---------------------------------------------------------------------------
# E5: real-data injection-recovery (preserves real values, errors, cadence)
# ---------------------------------------------------------------------------
def _load_real(key):
    d = np.load(f"cache_{key}_weekly.npz")
    return d["mjd"], d["y"], d["yerr"]


def experiment_E5(beta=1.5, n_trials=200, tol=50, n_null=30, seed=4,
                  amps=(0.5, 1.0, 2.0, 4.0)):
    """Inject a known change into the real light curve; measure recovery.

    Structural carriers (QPO on/off injection): PG 1553+113, OJ 287.
    Level carriers (level-step injection):        3C 454.3, CTA 102.
    Amplitude A is in units of the source's intrinsic (red-noise) log-flux std.
    The null red noise matches the source's intrinsic scatter and measurement
    error; BB's sigma_bb is the source's total observed scatter.
    """
    names = {"4FGL_J1555.7p1111": "PG 1553+113",
             "4FGL_J0854.8p2006": "OJ 287",
             "4FGL_J2253.9p1609": "3C 454.3",
             "4FGL_J2232.6p1143": "CTA 102"}
    rng = np.random.default_rng(seed)
    out = []

    for key, mode in (("4FGL_J1555.7p1111", "structural"),
                      ("4FGL_J0854.8p2006", "structural"),
                      ("4FGL_J2253.9p1609", "level"),
                      ("4FGL_J2232.6p1143", "level")):
        mjd, y, yerr = _load_real(key)
        n = len(y)
        t = np.arange(n, dtype=float)
        sig_med = float(np.median(yerr))
        sig_y = float(np.std(y))
        sig_red = float(np.sqrt(max(sig_y ** 2 - sig_med ** 2, 1e-12)))
        ymean = float(np.mean(y))

        null_fn = lambda: (timmer_konig(n, beta, rng) * sig_red
                           + rng.normal(0.0, sig_med, n) + ymean)
        c = matched_calibrate(t, null_fn, 0.0, target_far=1.0, n_null=n_null,
                              sigma_bb=sig_y)

        src = names[key]
        for A in amps:
            row = {"source": src, "mode": mode, "A": A}
            for name in ("sst", "bb"):
                hits = 0
                n_det = 0
                n_near = 0
                for _ in range(n_trials):
                    t0 = int(rng.integers(int(0.35 * n), int(0.65 * n)))
                    if mode == "structural":
                        sig = qpo_onoff(n, t0, t0 + 120, 0.05, A * sig_red)
                    else:
                        sig = level_step(n, t0, A * sig_red)
                    yinj = y + sig
                    if name == "sst":
                        di = _local_maxima(
                            np.nan_to_num(sst_score(yinj), nan=0.0), c["thr"], 5)
                    else:
                        di = detect_bb(t, yinj, c["sigma_bb"], p0=c["p0"])
                    hits += int(hit(di, t0, tol))
                    n_det += len(di)
                    n_near += int(np.sum(np.abs(di - t0) <= tol))
                row[f"{name}_completeness"] = hits / n_trials
                row[f"{name}_precision"] = n_near / max(n_det, 1)
                row[f"{name}_n_detections"] = n_det / n_trials
            out.append(row)
            print(f"E5 {src} ({mode}) A={A:.1f}: SST_C={row['sst_completeness']:.2f} "
                  f"BB_C={row['bb_completeness']:.2f}")

    return out


def main():
    results = {}
    cache = {}

    print("=" * 72)
    print("E1: matched-FAR calibration on f^-beta red noise")
    print("=" * 72)
    results["E1_calibration"] = experiment_E1()

    print("\n" + "=" * 72)
    print("E2: level-change (flare) injection-recovery under red noise")
    print("=" * 72)
    results["E2_level"] = experiment_E2(cache=cache)

    print("\n" + "=" * 72)
    print("E3: structural (frequency-step) injection-recovery under red noise")
    print("=" * 72)
    results["E3_frequency"] = experiment_E3(cache=cache)

    print("\n" + "=" * 72)
    print("E4: finite-coherence QPO (on/off) injection-recovery")
    print("=" * 72)
    results["E4_qpo_onoff"] = experiment_E4(cache=cache)

    print("\n" + "=" * 72)
    print("E5: real-data injection-recovery")
    print("=" * 72)
    results["E5_real"] = experiment_E5()

    with open("rednoise_results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print("\nsaved -> rednoise_results.json")


if __name__ == "__main__":
    main()
