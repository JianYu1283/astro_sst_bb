"""Window-parameter sensitivity for the A=4 frequency switch (reviewer point 4).

Reports SST completeness and precision for W in {20, 30, 40} (L = M = W//2,
r = 3), calibrated to matched FAR ~2 on a beta=1.5 red-noise null.
"""
import json
import numpy as np

from sst_vs_bayesian_blocks import sst_score, _local_maxima
from sst_rednoise_injection import red_null, freq_step, calibrate_sst, hit


def window_sensitivity(Ws=(20, 30, 40), beta=1.5, ratio=2.0, A=4.0,
                       n=600, f1=0.05, wsigma=0.3, n_trials=150, tol=50,
                       n_null=30, seed=7, target_far=2.0):
    rng = np.random.default_rng(seed)
    t0 = n // 2
    out = []
    for W in Ws:
        L = W // 2
        M = W // 2
        sst_kw = dict(window=W, lag=L, embed=M, ncomp=3)
        null_fn = lambda: red_null(n, beta, wsigma, rng)
        thr, far = calibrate_sst(null_fn, target_far=target_far, n_null=n_null,
                                 sst_kw=sst_kw)
        hits = 0
        n_det = 0
        n_near = 0
        for _ in range(n_trials):
            x = red_null(n, beta, wsigma, rng) + freq_step(n, t0, f1, f1 * ratio, A)
            di = _local_maxima(np.nan_to_num(sst_score(x, **sst_kw), nan=0.0),
                               thr, 5)
            hits += int(hit(di, t0, tol))
            n_det += len(di)
            n_near += int(np.sum(np.abs(di - t0) <= tol))
        out.append(dict(W=W, L=L, M=M, thr=float(thr), far=float(far),
                        completeness=hits / n_trials,
                        precision=n_near / max(n_det, 1),
                        n_det=n_det / n_trials))
        print("W=%d L=%d M=%d: thr=%.2f far=%.2f C=%.2f P=%.2f N=%.1f"
              % (W, L, M, thr, far, out[-1]["completeness"],
                 out[-1]["precision"], out[-1]["n_det"]))
    return out


if __name__ == "__main__":
    res = window_sensitivity()
    json.dump(res, open("window_sensitivity.json", "w"), indent=2)
    print("saved window_sensitivity.json")
