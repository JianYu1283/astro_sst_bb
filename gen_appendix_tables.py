"""
gen_appendix_tables.py -- emit LaTeX tabular bodies for Appendix D and E.

Appendix E: full real-data injection-recovery table (from E5_real.json), with
95% Wilson confidence intervals on the completeness proportions (n=200).
Appendix D: parameter-sensitivity tables (from param_sensitivity.json).

Prints tabular rows (no \\begin{table} wrapper); the table environments and
captions live in paper_sst_rev.tex.
"""
import json
import sys


def wilson(p, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    denom = 1 + z * z / n
    c = (p + z * z / (2 * n)) / denom
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / denom
    return max(0.0, c - h), min(1.0, c + h)


def r2(x):
    return round(x + 1e-9, 2)


def r1(x):
    return round(x + 1e-9, 1)


def ci_str(p, n):
    lo, hi = wilson(p, n)
    return "%.2f [%.2f, %.2f]" % (r2(p), lo, hi)


def appendix_E(n=200):
    rows = json.load(open("E5_real.json"))
    out = []
    for r in rows:
        inj = "QPO" if r["mode"] == "structural" else "step"
        out.append("%s & %s & %.1f & %s & %.2f & %.1f & %s & %.2f & %.1f \\\\"
                   % (r["source"], inj, r["A"],
                      ci_str(r["sst_completeness"], n),
                      r2(r["sst_precision"]), r1(r["sst_n_detections"]),
                      ci_str(r["bb_completeness"], n),
                      r2(r["bb_precision"]), r1(r["bb_n_detections"])))
    return "\n".join(out)


def _d1(d):
    out = []
    for r in d["noise"]:
        out.append("%.1f & %.2f & %.0e & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f \\\\"
                   % (r["wsigma"], r["thr"], r["p0"],
                      r["struct_C_sst"], r["struct_P_sst"],
                      r["struct_C_bb"], r["struct_P_bb"],
                      r["level_C_sst"], r["level_C_bb"]))
    return "\n".join(out)


def _d2(d):
    out = []
    for r in d["gap"]:
        out.append("%d & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f \\\\"
                   % (r["L"], r["gap_frac"], r["thr"],
                      r["C_sst"], r["P_sst"], r["C_bb"], r["P_bb"]))
    return "\n".join(out)


def _d3(d):
    out = []
    for r in d["tol"]:
        out.append("%d & %.2f & %.2f & %.1f & %.2f & %.2f & %.1f \\\\"
                   % (r["tol"], r["C_sst"], r["P_sst"], r["N_sst"],
                      r["C_bb"], r["P_bb"], r["N_bb"]))
    return "\n".join(out)


def _d4(d):
    out = []
    for r in d["t0"]:
        out.append("%.2f & %.2f & %.2f & %.2f & %.2f \\\\"
                   % (r["t0_frac"], r["C_sst"], r["P_sst"],
                      r["C_bb"], r["P_bb"]))
    return "\n".join(out)


def appendix_D():
    d = json.load(open("param_sensitivity.json"))
    print("=== D1 noise ===")
    print(_d1(d))
    print("=== D2 gap ===")
    print(_d2(d))
    print("=== D3 tol ===")
    print(_d3(d))
    print("=== D4 t0 ===")
    print(_d4(d))


if __name__ == "__main__":
    if "--D" in sys.argv:
        appendix_D()
    else:
        print(appendix_E())
