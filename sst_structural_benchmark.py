"""
sst_structural_benchmark.py
===========================

Does SST's *detection* (completeness) actually beat sliding spectral estimators
for ABRUPT frequency changes, or is its edge only in localization precision?

This is the decision experiment for the resubmission.  Two regimes:

  A. small frequency ratio  f2/f1 -> 1   (white noise)
  B. red-noise-dominated  (QPO buried in f^-beta red noise)

Detectors, all calibrated to the same false-alarm rate on a no-change null:
  * SST   (M-Z reconstruction-error ratio)  -- null = white noise
  * FFT   (sliding-window dominant freq)    -- null = stationary sinusoid
  * WAV   (Morlet CWT dominant freq)        -- null = stationary sinusoid

Signal is PHASE-CONTINUOUS (phase = 2*pi*cumsum(f)), so the switch changes the
frequency only, not the level -- no trivial step for any detector to exploit.

Author: Jian Yu
"""

import numpy as np
from sst_vs_bayesian_blocks import sst_score, _local_maxima


# ----------------------------------------------------------------------------
# Signal + noise
# ----------------------------------------------------------------------------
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


def gen_signal(n, t0, f1, f2, A=1.0, noise="white", sigma=0.2,
               beta=1.0, red_amp=1.0, rng=None):
    """Phase-continuous sinusoid: freq f1 for t<t0, f2 for t>=t0 (+ noise)."""
    t = np.arange(n, dtype=float)
    inst = np.where(t < t0, f1, f2)
    ph = 2.0 * np.pi * np.cumsum(inst)
    x = A * np.sin(ph)
    if noise == "white":
        x = x + rng.normal(0.0, sigma, n)
    elif noise == "red":
        x = x + red_amp * timmer_konig(n, beta, rng)
    return x


# ----------------------------------------------------------------------------
# Detector scores
# ----------------------------------------------------------------------------
def sst_sc(x, window=30, lag=15, embed=15, ncomp=3):
    return np.nan_to_num(sst_score(x, window=window, lag=lag,
                                   embed=embed, ncomp=ncomp), nan=0.0)


def stft_freq(x, w=40):
    """Sliding-window dominant frequency (Hann + parabolic peak interpolation)."""
    n = len(x)
    f = np.full(n, np.nan)
    win = np.hanning(2 * w)
    freqs = np.fft.rfftfreq(2 * w)
    df = freqs[1] - freqs[0]
    for t in range(w, n - w):
        seg = (x[t - w:t + w] - np.mean(x[t - w:t + w])) * win
        spec = np.abs(np.fft.rfft(seg)) ** 2
        k = 1 + int(np.argmax(spec[1:]))
        if 1 < k < len(spec) - 1:
            a = np.log(spec[k - 1] + 1e-30)
            b = np.log(spec[k] + 1e-30)
            c = np.log(spec[k + 1] + 1e-30)
            denom = a - 2.0 * b + c
            delta = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
            f[t] = freqs[k] + delta * df
        else:
            f[t] = freqs[k]
    return f


def wavelet_freq(x, w=40, f_min=0.02, f_max=0.20, n_scales=48):
    """Morlet CWT dominant frequency (vectorised over scales)."""
    n = len(x)
    x = x - x.mean()
    X = np.fft.fft(x)
    om = 2.0 * np.pi * np.fft.fftfreq(n)
    w0 = 6.0
    freqs = np.geomspace(f_min, f_max, n_scales)
    scales = w0 / (2.0 * np.pi * freqs)
    W = np.empty((n_scales, n))
    for i, s in enumerate(scales):
        psi = np.pi ** -0.25 * np.exp(-0.5 * (s * om - w0) ** 2)
        W[i] = np.abs(np.fft.ifft(X * np.conj(psi)))
    dom = np.full(n, np.nan)
    for t in range(w, n - w):
        dom[t] = freqs[int(np.argmax(W[:, t] ** 2))]
    return dom


def change_score(locfreq, w=40):
    """Boxcar frequency-difference score (median future vs median past)."""
    n = len(locfreq)
    s = np.zeros(n)
    for t in range(2 * w, n - 2 * w):
        s[t] = abs(np.median(locfreq[t:t + w]) - np.median(locfreq[t - w:t]))
    return s


# ----------------------------------------------------------------------------
# Calibration (match FAR = target on a no-change null)
# ----------------------------------------------------------------------------
def calibrate(score_fn, null_fn, target_far=1.0, n_null=40, lo=0.0, hi=None,
              rng=None):
    """Threshold giving ~target_far false detections per null series."""
    if hi is None:
        hi = 20.0
    zs = [score_fn(null_fn()) for _ in range(n_null)]
    best_thr, best_err = None, np.inf
    for thr in np.linspace(lo, hi, 400):
        far = np.mean([len(_local_maxima(z, thr, 5)) for z in zs])
        if abs(far - target_far) < best_err:
            best_err, best_thr = abs(far - target_far), thr
    return best_thr


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def hit(det_idx, t0, tol):
    if len(det_idx) == 0:
        return False
    return bool(np.any(np.abs(det_idx - t0) <= tol))


# ----------------------------------------------------------------------------
# Experiment A: small frequency ratio, white noise
# ----------------------------------------------------------------------------
def experiment_A(ratios=(1.02, 1.05, 1.08, 1.12, 1.2, 1.3, 1.5, 2.0, 3.0),
                 n=600, f1=0.05, A=1.0, sigma=0.2, n_trials=100, tol=50,
                 w=40, seed=42, target_far=1.0):
    rng = np.random.default_rng(seed)
    sst_kw = dict(window=30, lag=15, embed=15, ncomp=3)

    # nulls: SST on white noise; FFT/WAV on stationary sinusoid + white noise
    white_null = lambda: rng.normal(0.0, sigma, n)
    stat_null = lambda: gen_signal(n, n // 2, f1, f1, A, "white", sigma, rng=rng)

    thr_sst = calibrate(lambda x: sst_sc(x, **sst_kw), white_null,
                        target_far=target_far, rng=rng)
    thr_fft = calibrate(lambda x: change_score(stft_freq(x, w), w), stat_null,
                        target_far=target_far, hi=1.0, rng=rng)
    thr_wav = calibrate(lambda x: change_score(wavelet_freq(x, w), w), stat_null,
                        target_far=target_far, hi=1.0, rng=rng)

    print("=" * 78)
    print("Experiment A: white-noise small-Df sweep "
          f"(A={A}, sigma={sigma}, n={n}, n_trials={n_trials})")
    print(f"calibrated FAR={target_far}: thr_sst={thr_sst:.3f} "
          f"thr_fft={thr_fft:.4f} thr_wav={thr_wav:.4f}")
    print("=" * 78)
    hdr = (f"{'ratio':>6} {'Df':>8} | {'SST_C':>6} {'FFT_C':>6} {'WAV_C':>6} | "
           f"{'SST_prec':>9} {'FFT_prec':>9} {'WAV_prec':>9} | "
           f"{'SST_N':>6} {'FFT_N':>6} {'WAV_N':>6}")
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for ratio in ratios:
        f2 = f1 * ratio
        res = {"ratio": ratio, "Df": f2 - f1}
        for name, sc, thr in (("SST", lambda x: sst_sc(x, **sst_kw), thr_sst),
                              ("FFT", lambda x: change_score(stft_freq(x, w), w), thr_fft),
                              ("WAV", lambda x: change_score(wavelet_freq(x, w), w), thr_wav)):
            n_hit = 0
            n_det = 0
            n_near = 0
            for _ in range(n_trials):
                t0 = int(rng.integers(int(0.35 * n), int(0.65 * n)))
                x = gen_signal(n, t0, f1, f2, A, "white", sigma, rng=rng)
                di = _local_maxima(sc(x), thr, 5)
                if hit(di, t0, tol):
                    n_hit += 1
                n_det += len(di)
                n_near += int(np.sum(np.abs(di - t0) <= tol))
            res[name + "_C"] = n_hit / n_trials
            res[name + "_prec"] = n_near / max(n_det, 1)
            res[name + "_N"] = n_det / n_trials
        rows.append(res)
        print(f"{ratio:>6.2f} {res['Df']:>8.4f} | "
              f"{res['SST_C']:>6.2f} {res['FFT_C']:>6.2f} {res['WAV_C']:>6.2f} | "
              f"{res['SST_prec']:>9.3f} {res['FFT_prec']:>9.3f} {res['WAV_prec']:>9.3f} | "
              f"{res['SST_N']:>6.1f} {res['FFT_N']:>6.1f} {res['WAV_N']:>6.1f}")
    return rows


# ----------------------------------------------------------------------------
# Experiment B: red-noise-dominated (QPO in f^-beta red noise)
# ----------------------------------------------------------------------------
def experiment_B(red_amps=(0.0, 0.5, 1.0, 1.5, 2.0), beta=1.0, ratio=1.5,
                 n=600, f1=0.05, A=1.0, n_trials=100, tol=50, w=40, seed=7,
                 target_far=1.0):
    rng = np.random.default_rng(seed)
    sst_kw = dict(window=30, lag=15, embed=15, ncomp=3)

    print()
    print("=" * 78)
    print(f"Experiment B: red-noise regime (beta={beta}, ratio={ratio}, A={A})")
    print("=" * 78)
    hdr = (f"{'red_amp':>8} | {'SST_C':>6} {'FFT_C':>6} {'WAV_C':>6} | "
           f"{'SST_N':>6} {'FFT_N':>6} {'WAV_N':>6}")
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for ra in red_amps:
        # null: stationary QPO + red noise (no change)
        def stat_null():
            return gen_signal(n, n // 2, f1, f1, A, "red", 0.0, beta, ra, rng)

        def white_null():
            return ra * timmer_konig(n, beta, rng)

        thr_sst = calibrate(lambda x: sst_sc(x, **sst_kw), white_null,
                            target_far=target_far, rng=rng)
        thr_fft = calibrate(lambda x: change_score(stft_freq(x, w), w), stat_null,
                            target_far=target_far, hi=1.0, rng=rng)
        thr_wav = calibrate(lambda x: change_score(wavelet_freq(x, w), w), stat_null,
                            target_far=target_far, hi=1.0, rng=rng)

        res = {"red_amp": ra}
        for name, sc, thr in (("SST", lambda x: sst_sc(x, **sst_kw), thr_sst),
                              ("FFT", lambda x: change_score(stft_freq(x, w), w), thr_fft),
                              ("WAV", lambda x: change_score(wavelet_freq(x, w), w), thr_wav)):
            n_hit = 0
            n_det = 0
            for _ in range(n_trials):
                t0 = int(rng.integers(int(0.35 * n), int(0.65 * n)))
                x = gen_signal(n, t0, f1, f1 * ratio, A, "red", 0.0, beta, ra, rng)
                di = _local_maxima(sc(x), thr, 5)
                if hit(di, t0, tol):
                    n_hit += 1
                n_det += len(di)
            res[name + "_C"] = n_hit / n_trials
            res[name + "_N"] = n_det / n_trials
        rows.append(res)
        print(f"{ra:>8.2f} | "
              f"{res['SST_C']:>6.2f} {res['FFT_C']:>6.2f} {res['WAV_C']:>6.2f} | "
              f"{res['SST_N']:>6.1f} {res['FFT_N']:>6.1f} {res['WAV_N']:>6.1f}")
    return rows


if __name__ == "__main__":
    experiment_A()
    experiment_B()
