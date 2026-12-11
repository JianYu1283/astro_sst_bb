# Code for "Singular Spectrum Transformation and Bayesian blocks for gamma-ray light curves: complementary change-point detection under red noise"

This archive contains the analysis code that reproduces every figure and table in the paper.

## Dependencies

Python 3.8+ with `numpy`, `scipy`, `astropy`, and `matplotlib` (see `requirements.txt`).

## Data

The four Fermi-LAT weekly light curves used in the paper are included as
`cache_4FGL_J1555.7p1111_weekly.npz` (PG 1553+113), `cache_4FGL_J0854.8p2006_weekly.npz`
(OJ 287), `cache_4FGL_J2253.9p1609_weekly.npz` (3C 454.3) and
`cache_4FGL_J2232.6p1143_weekly.npz` (CTA 102). To re-download them (or fetch
other sources), call `fermi_demo.light_curve(source)`, which queries the
Fermi-LAT Light Curve Repository
(https://fermi.gsfc.nasa.gov/ssc/data/access/lat/LightCurveRepository/).

## Core implementation

- `sst_vs_bayesian_blocks.py` — the SST change score, the Bayesian-blocks
  wrapper, and the detector/calibration primitives.
- `sst_rednoise_injection.py` — the matched false-alarm-rate calibration under
  red noise and the injection-recovery suite (experiments E1-E5).

## Reproducing the figures

- `python make_rev_figs.py` — the complementarity demo, the synthetic summary
  figure, and the real-data completeness figure.
- `python make_case_figs.py` — the two real-data case studies.
- `python calibration_validity.py` — the calibration-validity figure and the
  calibration-convergence numbers (Appendix C).

## Reproducing the tables / experiments

Each script below writes a JSON with the numbers quoted in the paper.

- `python sst_rednoise_injection.py` — E1-E5: matched-FAR calibration, level,
  structural, finite-coherence QPO, and real-data injection-recovery
  (`rednoise_results.json`, `E5_real.json`).
- `python window_sensitivity.py` — the window sweep of Section 3.4.
- `python param_sensitivity.py` — the parameter sweeps of Section 3.6 and
  Appendix D.
- `python gap_sensitivity.py` — the missing-bin sweep of Section 3.7.
- `python drifting_qpo.py` — the drifting-QPO test of Section 3.5.
- `python asymmetric_errors.py` — the asymmetric-error test of Section 3.8.
- `python per_source_fap.py` — the per-source false-alarm probabilities of
  Section 4.1.
- `python classification.py` — the variability-type ROC test of Section 4.2.
- `python gen_appendix_tables.py` — LaTeX rows for Appendices D and E.

## Diagnostics (not required to reproduce the paper)

These reproduce the robustness checks discussed in Section 4.1 and the
Discussion, and are included for completeness:

- `python sst_w_sweep_fap.py` — window-sweep FAP with a Bonferroni correction.
- `python fit_beta_fap.py` — per-source power-spectrum slope fit and FAP.

## License

MIT. Copyright (c) 2026 Jian Yu.

If you use this code, please cite the accompanying paper.
