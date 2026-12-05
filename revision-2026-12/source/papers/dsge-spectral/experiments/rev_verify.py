"""Adversarial verification: every numeric claim added in the PRL revision is
re-checked against the stored JSON artifacts. Hardcoded values are exactly what
the manuscript (main.tex) prints; a mismatch beyond tolerance is a transcription
bug. Run: python rev_verify.py  ->  prints PASS/FAIL per claim, exits nonzero on
any failure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
REV = RES / "revision_2026-06-12"
SB = RES / "stats_basis"
TOL = 6e-4  # manuscript rounds to 4 dp / percentages to 1 dp
fails = []


def chk(label, claim, actual, tol=TOL):
    ok = actual is not None and abs(claim - actual) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: manuscript={claim} artifact={actual}")
    if not ok:
        fails.append(label)


# ---- R1 lambda table (tab:lambda) ----
print("== tab:lambda (R1) ==")
L = json.load(open(REV / "R1_lambda_sweep.json"))
LAM = {"1e-4": "lambda=0.0001", "1e-3": "lambda=0.001", "1e-2": "lambda=0.01",
       "1e-1": "lambda=0.1", "lw": "ledoitwolf"}
exp_lambda = {
    "rf_2g": [0.5673, 0.5686, 0.5615, 0.5475, 0.5668],
    "rf_5g": [0.7011, 0.7031, 0.7053, 0.6660, 0.7036],
    "cwru10": [0.7273, 0.7283, 0.7258, 0.7092, 0.7280],
    "har":   [0.7778, 0.7781, 0.7766, 0.7780, 0.7817],
}
for ds, vals in exp_lambda.items():
    for v, key in zip(vals, LAM.values()):
        chk(f"lambda {ds} {key}", v, L[ds][key]["mean"])

# ---- R2 strong baselines (tab:strong); deltas are C2 - method ----
print("== tab:strong (R2) ==")
S2 = json.load(open(REV / "R2_strong_baselines.json"))
exp_strong = {  # ds: (C2, [(method, mean, delta_C2_minus_method)])
    "rf_2g": (0.5615, [("SVM_RBF", 0.6048, -0.043), ("RandomForest", 0.6021, -0.041), ("HistGB", 0.5979, -0.036)]),
    "rf_5g": (0.7053, [("SVM_RBF", 0.7509, -0.046), ("RandomForest", 0.7399, -0.035), ("HistGB", 0.7291, -0.024)]),
    "cwru10": (0.7258, [("SVM_RBF", 0.7406, -0.015), ("RandomForest", 0.7237, 0.002), ("HistGB", 0.7299, -0.004)]),
    "har": (0.7766, [("SVM_RBF", 0.7891, -0.013), ("RandomForest", 0.7859, -0.009), ("HistGB", 0.8005, -0.024)]),
}
for ds, (c2, methods) in exp_strong.items():
    chk(f"strong {ds} C2", c2, S2[ds]["C2_mean"])
    for m, mean, dlt in methods:
        chk(f"strong {ds} {m} mean", mean, S2[ds][m]["mean"])
        chk(f"strong {ds} {m} dC2", dlt, S2[ds][m]["delta_mean"], tol=6e-4)

# ---- R3 GAM knots (tab:gamknots) ----
print("== tab:gamknots (R3) ==")
G = json.load(open(REV / "R3_gam_knots.json"))
exp_gam = {
    "rf_2g": (0.5615, [0.5842, 0.5886, 0.5931, 0.5931]),
    "rf_5g": (0.7053, [0.7144, 0.7178, 0.7204, 0.7181]),
    "cwru10": (0.7258, [0.7300, 0.7327, 0.7339, 0.7331]),
    "har": (0.7766, [0.7749, 0.7736, 0.7731, 0.7746]),
}
for ds, (c2, gams) in exp_gam.items():
    chk(f"gam {ds} C2", c2, G[ds]["C2_mean"])
    for key, v in zip(["GAM_k3", "GAM_k5", "GAM_k8", "GAM_tuned"], gams):
        chk(f"gam {ds} {key}", v, G[ds][key]["mean"])

# ---- R4 CWRU nc (tab:nccwru) ----
print("== tab:nccwru (R4) ==")
N = json.load(open(REV / "R4_nc_cwru.json"))["n_c_sweep"]
exp_nc = {50: (0.6756, 0.6776, -0.0021, 0.0090), 100: (0.7069, 0.6987, 0.0082, 0.0247),
          200: (0.7151, 0.7042, 0.0108, 0.0267), 400: (0.7215, 0.7069, 0.0146, 0.0231),
          800: (0.7261, 0.7094, 0.0168, 0.0220), 1600: (0.7279, 0.7103, 0.0177, 0.0187)}
byc = {r["n_c"]: r for r in N}
for nc, (c2, qda, dq, dl) in exp_nc.items():
    chk(f"nc {nc} C2", c2, byc[nc]["c2_f1"])
    chk(f"nc {nc} QDA", qda, byc[nc]["qda_f1"], tol=6e-4)
    chk(f"nc {nc} dC2-QDA", dq, byc[nc]["delta_c2_qda"], tol=6e-4)
    chk(f"nc {nc} dC2-LR", dl, byc[nc]["delta_c2_lr"], tol=6e-4)

# ---- R5 Wilson-Hilferty (tab:wh) ----
print("== tab:wh (R5) ==")
W = json.load(open(REV / "R5_wilson_hilferty.json"))
exp_wh = {  # ds: (raw_skew, raw_exkurt, log_skew, log_exkurt)
    "rf_2g": (5.69, 54.9, 0.45, -0.05), "rf_5g": (10.48, 264.2, 0.21, -0.18),
    "cwru10": (16.25, 765.1, -0.10, 0.74), "har": (10.75, 172.1, 1.54, 5.00)}
for ds, (rs, rk, ls, lk) in exp_wh.items():
    chk(f"wh {ds} raw skew", rs, W[ds]["raw_D2"]["skew"], tol=6e-3)
    chk(f"wh {ds} raw exkurt", rk, W[ds]["raw_D2"]["excess_kurtosis"], tol=0.2)
    chk(f"wh {ds} log skew", ls, W[ds]["log_D2"]["skew"], tol=6e-3)
    chk(f"wh {ds} log exkurt", lk, W[ds]["log_D2"]["excess_kurtosis"], tol=6e-3)

# ---- R6 ghosh bootstrap (inline + contributions) ----
print("== ghosh bootstrap (R6) ==")
B = json.load(open(REV / "R6_ghosh_bootstrap.json"))
chk("ghosh rho", 0.61, B["spearman_rho"], tol=6e-3)
chk("ghosh CI lo", 0.28, B["ci95"][0], tol=6e-3)
chk("ghosh CI hi", 0.77, B["ci95"][1], tol=6e-3)
chk("ghosh P(rho>0)", 0.998, B["frac_positive"], tol=2e-3)

# ---- Table 1 / Table 2 headline numbers (manuscript prints, 3 dp) ----
print("== headline cross-checks (Table 1, 3 dp as printed) ==")
for ds, mc2 in [("cv_rf_2g.json", "0.561"), ("cv_rf_5g.json", "0.705"),
                ("cv_cwru.json", "0.726"), ("cv_har.json", "0.777")]:
    d = json.load(open(SB / ds))
    art = format(d["mean"]["C2"], ".3f")
    ok = art == mc2
    print(f"  [{'PASS' if ok else 'FAIL'}] Table1 {ds} C2 (3dp): manuscript={mc2} artifact={art}")
    if not ok:
        fails.append(f"Table1 {ds} C2")

print()
if fails:
    print(f"VERIFICATION FAILED: {len(fails)} mismatch(es): {fails}")
    sys.exit(1)
print("ALL MANUSCRIPT NUMBERS VERIFIED AGAINST ARTIFACTS")
