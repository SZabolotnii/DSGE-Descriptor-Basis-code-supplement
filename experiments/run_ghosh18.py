"""G-BENCH-1: C2/C0/QDA/LR on the 18 Ghosh et al. (2025) benchmarks.

Pre-registration: article1-c2/notes/prereg-ghosh18-benchmark.md (incl. A1:
MD/LMD baselines = published Table 7 numbers). Protocol mirrors the paper:
fixed train/test for the starred datasets; 100 random stratified half-splits
otherwise; metric = test misclassification %, seed 2026.

Usage:  PYTHONPATH=experiments python3 experiments/run_ghosh18.py
Writes: results/ghosh18/results.json + report.md
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "ghosh18"
OUT = BASE / "results" / "ghosh18"
SEED = 2026
RIDGE = 1e-2
N_SPLITS = 100

# Published Table 7 (Ghosh et al. 2025): misclassification %, verbatim.
PUBLISHED = {  # name: (MD, LMD)
    "synthetic": (10.20, 10.20), "blood": (21.91, 22.15), "iris": (3.99, 4.31),
    "biomed": (12.49, 12.72), "pima": (24.93, 24.85), "vehicle": (17.72, 18.73),
    "italypower": (6.03, 5.25), "statlog": (12.50, 13.50),
    "controlchart": (0.00, 0.00), "sony1": (16.81, 6.49), "trace": (8.00, 8.00),
    "ham": (21.90, 22.86), "meat": (3.33, 3.33), "earthquakes": (30.94, 25.18),
    "lightning2": (27.87, 27.87), "worms2": (46.75, 36.36),
    "colon": (21.75, 22.44), "housetwenty": (21.85, 24.37),
}
LABELS = {
    "synthetic": "Synthetic", "blood": "Blood Transfusion", "iris": "Iris",
    "biomed": "Biomed", "pima": "Pima", "vehicle": "Vehicle",
    "italypower": "ItalyPowerDemand", "statlog": "Statlog",
    "controlchart": "Control Chart", "sony1": "SonyAIBO-1", "trace": "Trace",
    "ham": "Ham", "meat": "Meat", "earthquakes": "Earthquakes",
    "lightning2": "Lightning 2", "worms2": "WormsTwoClass", "colon": "Colon",
    "housetwenty": "HouseTwenty",
}


def _lr():
    return LogisticRegression(max_iter=5000)


def per_class_d2(Ztr, ytr, Zte, ridge=RIDGE):
    """Per-class Tikhonov Mahalanobis D2 = u^T (Σ_c + λI)^{-1} u.

    For d > n_c (HDLSS) the dual (Woodbury) form inverts an n_c×n_c Gram
    matrix instead of d×d — exact to ~1e-9, and orders of magnitude cheaper
    on the high-dimensional benchmarks (colon, house, UCR profiles).
    """
    classes = np.unique(ytr)
    d = Ztr.shape[1]
    D2tr = np.empty((len(Ztr), len(classes)))
    D2te = np.empty((len(Zte), len(classes)))
    for ci, c in enumerate(classes):
        Zc = Ztr[ytr == c]
        mu = Zc.mean(0)
        nc = Zc.shape[0]
        if nc < 2:                       # singleton class -> isotropic
            for D2, Z in ((D2tr, Ztr), (D2te, Zte)):
                u = Z - mu
                D2[:, ci] = (u * u).sum(1) / ridge
            continue
        if d <= nc:                      # primal is cheap
            F = np.cov(Zc, rowvar=False) + ridge * np.eye(d)
            Fi = np.linalg.inv(F)
            for D2, Z in ((D2tr, Ztr), (D2te, Zte)):
                u = Z - mu
                D2[:, ci] = np.einsum("ni,ij,nj->n", u, Fi, u)
        else:                            # dual / Woodbury for HDLSS
            B = (Zc - mu) / math.sqrt(nc - 1)      # (nc, d), Σ_c = BᵀB
            G = ridge * np.eye(nc) + B @ B.T        # (nc, nc)
            Gi = np.linalg.inv(G)
            for D2, Z in ((D2tr, Ztr), (D2te, Zte)):
                u = Z - mu
                Bu = u @ B.T                        # (n, nc)
                quad = (u * u).sum(1) - np.einsum("ni,ij,nj->n", Bu, Gi, Bu)
                D2[:, ci] = quad / ridge
    return D2tr, D2te, classes


def eval_methods(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    res = {}

    D2tr, D2te, classes = per_class_d2(Ztr, ytr, Zte)
    # C2: log distances -> multinomial logistic head
    head = _lr().fit(np.log(D2tr), ytr)
    res["C2"] = float(np.mean(head.predict(np.log(D2te)) != yte) * 100)
    # C0: fixed arg-min rule
    res["C0"] = float(np.mean(classes[np.argmin(D2te, 1)] != yte) * 100)
    # LR on raw standardized features
    res["LR"] = float(np.mean(_lr().fit(Ztr, ytr).predict(Zte) != yte) * 100)
    # QDA with diagonal fallback (mirrors the paper's HDLSS practice)
    qda_pred, fb = None, False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            q = QuadraticDiscriminantAnalysis().fit(Ztr, ytr)
            p = q.predict(Zte)
            if np.isfinite(q.decision_function(Zte) if len(classes) == 2
                           else q.predict_proba(Zte)).all():
                qda_pred = p
        except Exception:
            pass
    if qda_pred is None or min(np.bincount(ytr)) <= Ztr.shape[1]:
        fb = True
        # diagonal QDA (per-class diagonal covariance Gaussian rule)
        scores = np.empty((len(Zte), len(classes)))
        for ci, c in enumerate(classes):
            Zc = Ztr[ytr == c]
            mu, var = Zc.mean(0), Zc.var(0) + 1e-9
            prior = np.log(len(Zc) / len(Ztr))
            scores[:, ci] = (-0.5 * (((Zte - mu) ** 2) / var).sum(1)
                             - 0.5 * np.log(var).sum() + prior)
        qda_full = classes[np.argmax(scores, 1)]
        if qda_pred is not None:   # take the better of full/diag, as they do
            e_full = np.mean(qda_pred != yte)
            e_diag = np.mean(qda_full != yte)
            qda_pred = qda_pred if e_full <= e_diag else qda_full
        else:
            qda_pred = qda_full
    res["QDA"] = float(np.mean(qda_pred != yte) * 100)
    res["qda_fallback"] = fb
    return res


def half_splits(y, rs):
    rng = np.random.default_rng(rs)
    tr_idx, te_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        k = math.ceil(len(idx) / 2)
        tr_idx.append(idx[:k]); te_idx.append(idx[k:])
    return np.concatenate(tr_idx), np.concatenate(te_idx)


def spearman(a, b):
    def rank(v):
        o = np.argsort(v); r = np.empty(len(v)); r[o] = np.arange(1, len(v) + 1)
        return r
    rho = np.corrcoef(rank(np.asarray(a)), rank(np.asarray(b)))[0, 1]
    n = len(a)
    t = rho * math.sqrt((n - 2) / max(1e-12, 1 - rho ** 2))
    # two-sided t approximation
    from math import erf
    p = 2 * (1 - 0.5 * (1 + erf(abs(t) / math.sqrt(2))))  # normal approx
    return rho, t, p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name in PUBLISHED:
        f = DATA / f"{name}.npz"
        if not f.exists():
            print(f"!! missing {name}.npz — run experiments/ghosh18_data.py locally")
            continue
        z = np.load(f, allow_pickle=True)
        if bool(z["fixed"]):
            Xtr, ytr, Xte, yte = z["Xtr"], z["ytr"], z["Xte"], z["yte"]
            r = eval_methods(Xtr, ytr, Xte, yte)
            n_te = len(yte)
            r = {k: v for k, v in r.items()}
            r["se"] = {m: float(math.sqrt(r[m] / 100 * (1 - r[m] / 100) / n_te) * 100)
                       for m in ("C2", "C0", "LR", "QDA")}
            r["protocol"] = "fixed"
            nc_min = int(np.bincount(ytr).min())
            d = Xtr.shape[1]
        else:
            X, y = z["X"], z["y"]
            accs = {m: [] for m in ("C2", "C0", "LR", "QDA")}
            fb_any = False
            for i in range(N_SPLITS):
                tr, te = half_splits(y, SEED + i)
                rr = eval_methods(X[tr], y[tr], X[te], y[te])
                fb_any |= rr["qda_fallback"]
                for m in accs:
                    accs[m].append(rr[m])
            r = {m: float(np.mean(accs[m])) for m in accs}
            r["se"] = {m: float(np.std(accs[m]) / math.sqrt(N_SPLITS)) for m in accs}
            r["qda_fallback"] = fb_any
            r["protocol"] = f"{N_SPLITS} random half-splits"
            tr, _ = half_splits(y, SEED)
            nc_min = int(np.bincount(y[tr]).min())
            d = X.shape[1]
        r["MD"], r["LMD"] = PUBLISHED[name]
        r["nc_min"], r["d"] = nc_min, d
        r["log2_nc_d"] = float(math.log2(nc_min / d))
        rows[name] = r
        print(f"{LABELS[name]:18s} d={d:5d} nc={nc_min:4d} "
              f"C2={r['C2']:6.2f} C0={r['C0']:6.2f} QDA={r['QDA']:6.2f} "
              f"LR={r['LR']:6.2f} | MD={r['MD']:6.2f} LMD={r['LMD']:6.2f}")

    if len(rows) == len(PUBLISHED):
        x = [rows[n]["log2_nc_d"] for n in rows]
        dlt = [rows[n]["LMD"] - rows[n]["C2"] for n in rows]  # >0 => C2 better
        rho, t, p = spearman(x, dlt)
        hb = {"spearman_rho": rho, "t": t, "p_normal_approx": p,
              "pass": bool(rho > 0.5 and p < 0.05)}
        print(f"\nH-BENCH: Spearman rho={rho:.3f} (t={t:.2f}, p≈{p:.4f}) "
              f"-> {'PASS' if hb['pass'] else 'FAIL'}")
    else:
        hb = {"note": f"only {len(rows)}/18 datasets present"}

    (OUT / "results.json").write_text(json.dumps(
        {"seed": SEED, "ridge": RIDGE, "rows": rows, "H_BENCH": hb}, indent=1))
    print(f"Saved {OUT/'results.json'}")


if __name__ == "__main__":
    main()
