"""
param_sensitivity.py -- parameter sensitivity of the matched-FAR results.

Four robustness sweeps at beta=1.5 (the representative slope), each
recalibrating both detectors at matched FAR so the comparison stays matched-FAR:

  (1) measurement-noise level   wsigma in {0.1, 0.3, 0.5}
        structural A=4, ratio=2 : SST/BB completeness + precision
        level       A=5, tau=30 : SST/BB completeness
  (2) SST past/current gap (lag) L in {10, 15, 20} at fixed W=30, M=15, r=3
  (3) localisation tolerance     tol in {30, 50, 80}   (structural A=4, ratio=2)
  (4) injection location         t0 in {0.35n, 0.50n, 0.65n} (structural A=4)

Outputs param_sensitivity.json.
"""
import json
import numpy as np

from sst_vs_bayesian_blocks import sst_score, _local_maxima, detect_bb, inject_flare
from sst_rednoise_injection import (red_null, freq_step, level_step,
                                    matched_calibrate, calibrate_bb,
                                    calibrate_sst, hit)


def _run(name, t, x, c, sst_kw):
    if name == "sst":
        return _local_maxima(np.nan_to_num(sst_score(x, **sst_kw), nan=0.0),
                             c["thr"], 5)
    return detect_bb(t, x, c["sigma_bb"], p0=c["p0"])


def _detector(name, t, sig_fn, c, sst_kw, n_trials, t0, tol):
    hits = ndet = nnear = 0
    for _ in range(n_trials):
        di = _run(name, t, sig_fn(), c, sst_kw)
        hits += int(hit(di, t0, tol))
        ndet += len(di)
        nnear += int(np.sum(np.abs(di - t0) <= tol))
    return dict(completeness=hits / n_trials,
                precision=nnear / max(ndet, 1),
                n_det=ndet / n_trials)


def structural(n, beta, wsigma, A, ratio, f1, t0, tol, rng, c, sst_kw,
               n_trials):
    out = {}
    for name in ("sst", "bb"):
        fn = (lambda: red_null(n, beta, wsigma, rng)
              + freq_step(n, t0, f1, f1 * ratio, A))
        out[name] = _detector(name, np.arange(n, dtype=float), fn, c, sst_kw,
                              n_trials, t0, tol)
    return out


def level(n, beta, wsigma, A, tau, t0, tol, rng, c, sst_kw, n_trials):
    out = {}
    for name in ("sst", "bb"):
        fn = (lambda: inject_flare(red_null(n, beta, wsigma, rng), t0, A, tau,
                                   40.0))
        out[name] = _detector(name, np.arange(n, dtype=float), fn, c, sst_kw,
                              n_trials, t0, tol)
    return out


def noise_sweep(n, beta, n_trials, tol, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    t0 = n // 2
    rows = []
    for wsigma in (0.1, 0.3, 0.5):
        null_fn = lambda: red_null(n, beta, wsigma, rng)
        c = matched_calibrate(t, null_fn, wsigma, target_far=1.0, n_null=30)
        kw = dict(window=30, lag=15, embed=15, ncomp=3)
        s = structural(n, beta, wsigma, 4.0, 2.0, 0.05, t0, tol, rng, c, kw,
                       n_trials)
        lv = level(n, beta, wsigma, 5.0, 30, t0, tol, rng, c, kw, n_trials)
        rows.append(dict(wsigma=wsigma, thr=round(c["thr"], 2),
                         p0=float(c["p0"]),
                         struct_C_sst=round(s["sst"]["completeness"], 2),
                         struct_P_sst=round(s["sst"]["precision"], 2),
                         struct_C_bb=round(s["bb"]["completeness"], 2),
                         struct_P_bb=round(s["bb"]["precision"], 2),
                         level_C_sst=round(lv["sst"]["completeness"], 2),
                         level_C_bb=round(lv["bb"]["completeness"], 2)))
        print("wsigma=%.1f thr=%.2f p0=%.1e | struct SST C=%.2f P=%.2f  "
              "BB C=%.2f P=%.2f | level SST C=%.2f BB C=%.2f"
              % (wsigma, c["thr"], c["p0"],
                 s["sst"]["completeness"], s["sst"]["precision"],
                 s["bb"]["completeness"], s["bb"]["precision"],
                 lv["sst"]["completeness"], lv["bb"]["completeness"]))
    return rows


def gap_sweep(n, beta, n_trials, tol, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    t0 = n // 2
    wsigma = 0.3
    sigma_bb = float(np.sqrt(1.0 + wsigma ** 2))
    null_fn = lambda: red_null(n, beta, wsigma, rng)
    p0, far_bb = calibrate_bb(t, null_fn, sigma_bb, 1.0, n_null=30)
    rows = []
    for L in (10, 15, 20):
        kw = dict(window=30, lag=L, embed=15, ncomp=3)
        thr, far_sst = calibrate_sst(null_fn, far_bb, n_null=30, sst_kw=kw)
        c = dict(thr=thr, p0=p0, sigma_bb=sigma_bb)
        s = structural(n, beta, wsigma, 4.0, 2.0, 0.05, t0, tol, rng, c, kw,
                       n_trials)
        rows.append(dict(L=L, gap_frac=round(L / 30, 2), thr=round(thr, 2),
                         C_sst=round(s["sst"]["completeness"], 2),
                         P_sst=round(s["sst"]["precision"], 2),
                         C_bb=round(s["bb"]["completeness"], 2),
                         P_bb=round(s["bb"]["precision"], 2)))
        print("L=%2d (gap %.2f) thr=%.2f | SST C=%.2f P=%.2f  BB C=%.2f P=%.2f"
              % (L, L / 30, thr, s["sst"]["completeness"],
                 s["sst"]["precision"], s["bb"]["completeness"],
                 s["bb"]["precision"]))
    return rows


def tol_sweep(n, beta, n_trials, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    t0 = n // 2
    wsigma = 0.3
    c = matched_calibrate(t, lambda: red_null(n, beta, wsigma, rng), wsigma,
                          target_far=1.0, n_null=30)
    kw = dict(window=30, lag=15, embed=15, ncomp=3)
    # one shared set of trial series, scored at three tolerances
    trials = [red_null(n, beta, wsigma, rng)
              + freq_step(n, t0, 0.05, 0.10, 4.0) for _ in range(n_trials)]
    rows = []
    for tol in (30, 50, 80):
        row = dict(tol=tol)
        for name in ("sst", "bb"):
            hits = ndet = nnear = 0
            for x in trials:
                di = _run(name, t, x, c, kw)
                hits += int(hit(di, t0, tol))
                ndet += len(di)
                nnear += int(np.sum(np.abs(di - t0) <= tol))
            row["C_" + name] = round(hits / n_trials, 2)
            row["P_" + name] = round(nnear / max(ndet, 1), 2)
            row["N_" + name] = round(ndet / n_trials, 2)
        rows.append(row)
        print("tol=%d | SST C=%.2f P=%.2f N=%.2f  BB C=%.2f P=%.2f N=%.2f"
              % (tol, row["C_sst"], row["P_sst"], row["N_sst"],
                 row["C_bb"], row["P_bb"], row["N_bb"]))
    return rows


def t0_sweep(n, beta, n_trials, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    wsigma = 0.3
    c = matched_calibrate(t, lambda: red_null(n, beta, wsigma, rng), wsigma,
                          target_far=1.0, n_null=30)
    kw = dict(window=30, lag=15, embed=15, ncomp=3)
    tol = 50
    rows = []
    for frac in (0.35, 0.5, 0.65):
        t0 = int(frac * n)
        s = structural(n, beta, wsigma, 4.0, 2.0, 0.05, t0, tol, rng, c, kw,
                       n_trials)
        rows.append(dict(t0_frac=frac,
                         C_sst=round(s["sst"]["completeness"], 2),
                         P_sst=round(s["sst"]["precision"], 2),
                         C_bb=round(s["bb"]["completeness"], 2),
                         P_bb=round(s["bb"]["precision"], 2)))
        print("t0=%.2f n | SST C=%.2f P=%.2f  BB C=%.2f P=%.2f"
              % (frac, s["sst"]["completeness"], s["sst"]["precision"],
                 s["bb"]["completeness"], s["bb"]["precision"]))
    return rows


if __name__ == "__main__":
    n, beta, n_trials, tol = 600, 1.5, 150, 50
    out = dict(noise=noise_sweep(n, beta, n_trials, tol, seed=11),
               gap=gap_sweep(n, beta, n_trials, tol, seed=12),
               tol=tol_sweep(n, beta, n_trials, seed=13),
               t0=t0_sweep(n, beta, n_trials, seed=14))
    json.dump(out, open("param_sensitivity.json", "w"), indent=2)
    print("saved param_sensitivity.json")
