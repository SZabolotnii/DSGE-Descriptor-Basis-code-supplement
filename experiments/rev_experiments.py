"""PRL revision experiments (2026-06-12 -> 2026-06-13).

Addresses the adequate reviewer requests with controlled, leakage-safe,
cache-driven runs (seed 2026). One JSON per experiment under
results/revision_2026-06-12/.

  R1 lambda      Q2  : C2 macro-F1 vs Tikhonov lambda in {1e-4,1e-3,1e-2,1e-1}
                       and a Ledoit-Wolf shrinkage F_c, all 4 datasets, 15 splits.
  R2 strong      Q4  : SVM-RBF, RandomForest, HistGradientBoosting on the SAME
                       descriptors vs C2 (paired Delta + Wilcoxon), 15 splits.
                       (SVM-RBF on a capped stratified train subsample; RF/HGB full.)
  R3 gamknots    Q3  : GAM head with n_knots in {3,5,8} chosen on an INNER split,
                       re-checking whether the GAM>C2 spectral conclusion holds.
  R4 nc_cwru     Q6  : n_c sweep on CWRU-10 (the requested non-HAR dataset).
  R5 wh          Q8  : within-class distribution of D^2 vs log D^2 (skew, excess
                       kurtosis, D'Agostino normaltest) -- the Wilson-Hilferty
                       stabilization premise.
  R6 ghoshboot   Q7  : nonparametric bootstrap 95% CI for the Ghosh18 Spearman rho.

All heads mirror the manuscript: log D^2_c features -> StandardScaler ->
multinomial LogisticRegression at default L2.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import stats as sps
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVC

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
_TOOLKIT = _HERE.parents[1] / "toolkit"   # standalone-supplement layout
if str(_TOOLKIT) not in sys.path:
    sys.path.insert(0, str(_TOOLKIT))

from splits import grouped_split  # noqa: E402
from stats_basis import c2_kunchenko_mahalanobis  # noqa: E402
from baseline_pack import per_class_mahalanobis  # noqa: E402

SEED = 2026
N_SPLITS = 15
CACHE = _HERE.parent / "results" / "revision_2026-06-12" / "cache"
OUT = _HERE.parent / "results" / "revision_2026-06-12"
OUT.mkdir(parents=True, exist_ok=True)
DATASETS = ["rf_2g", "rf_5g", "cwru10", "har"]
SPECTRAL = ["rf_2g", "rf_5g", "cwru10"]      # spectral-profile tasks
SVM_TRAIN_CAP = 8000                          # cap for the O(n^2) RBF fit


def load(name):
    z = np.load(CACHE / f"{name}.npz")
    return z["S"], z["y"], z["g"]


def _f1(yt, yp):
    return float(f1_score(yt, yp, average="macro"))


def _fit_lr_head(Z_tr, y_tr, Z_te):
    sc = StandardScaler().fit(Z_tr)
    clf = LogisticRegression(max_iter=2000, n_jobs=1).fit(sc.transform(Z_tr), y_tr)
    return clf.predict(sc.transform(Z_te))


def splits_for(g, n=N_SPLITS):
    return [grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED + i)
            for i in range(n)]


def _wilcoxon(a, b):
    d = np.asarray(a) - np.asarray(b)
    if len(set(np.round(d, 12))) <= 1:
        return None
    return float(sps.wilcoxon(a, b).pvalue)


def _paired(c2, other):
    c2, other = np.asarray(c2), np.asarray(other)
    d = c2 - other
    return dict(c2_mean=float(c2.mean()), other_mean=float(other.mean()),
                delta_mean=float(d.mean()), delta_std=float(d.std()),
                delta_min=float(d.min()), delta_max=float(d.max()),
                c2_wins=int((d > 0).sum()), n=len(d),
                wilcoxon_p=_wilcoxon(c2, other))


# --------------------------------------------------------------------------- #
# R1  lambda sweep + Ledoit-Wolf
# --------------------------------------------------------------------------- #
def c2_ledoitwolf(S_tr, y_tr, S_te):
    """C2 features with a Ledoit-Wolf shrinkage estimate of F_c (no fixed lambda)."""
    classes = np.unique(y_tr)
    sc = StandardScaler().fit(S_tr)
    Z_tr, Z_te = sc.transform(S_tr), sc.transform(S_te)
    ftr = np.empty((Z_tr.shape[0], len(classes)))
    fte = np.empty((Z_te.shape[0], len(classes)))
    for ci, c in enumerate(classes):
        Zc = Z_tr[y_tr == c]
        mu = Zc.mean(0)
        Finv = np.linalg.inv(LedoitWolf().fit(Zc).covariance_ + 1e-9 * np.eye(Z_tr.shape[1]))
        dtr, dte = Z_tr - mu, Z_te - mu
        ftr[:, ci] = np.einsum("ni,ij,nj->n", dtr, Finv, dtr)
        fte[:, ci] = np.einsum("ni,ij,nj->n", dte, Finv, dte)
    return np.log(ftr + 1e-9), np.log(fte + 1e-9)


def r1_lambda():
    lambdas = [1e-4, 1e-3, 1e-2, 1e-1]
    out = {}
    for name in DATASETS:
        S, y, g = load(name)
        sp = splits_for(g)
        rec = {f"lambda={lam:g}": [] for lam in lambdas}
        rec["ledoitwolf"] = []
        for tr, te in sp:
            for lam in lambdas:
                ztr, zte = c2_kunchenko_mahalanobis(S[tr], y[tr], S[te], ridge=lam)
                rec[f"lambda={lam:g}"].append(_f1(y[te], _fit_lr_head(ztr, y[tr], zte)))
            ztr, zte = c2_ledoitwolf(S[tr], y[tr], S[te])
            rec["ledoitwolf"].append(_f1(y[te], _fit_lr_head(ztr, y[tr], zte)))
        out[name] = {k: dict(mean=float(np.mean(v)), std=float(np.std(v)),
                             per_split=[float(x) for x in v]) for k, v in rec.items()}
        msg = "  ".join(f"{k.split('=')[-1] if '=' in k else k}={np.mean(v):.4f}"
                        for k, v in rec.items())
        print(f"[R1 lambda] {name:7s} {msg}", flush=True)
    (OUT / "R1_lambda_sweep.json").write_text(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------- #
# R2  strong discriminative baselines on the same descriptors
# --------------------------------------------------------------------------- #
def _svm_rbf(S_tr, y_tr, S_te, seed):
    """RBF SVM; (C, gamma) chosen on a stratified inner split; train capped."""
    rng = np.random.default_rng(seed)
    if len(y_tr) > SVM_TRAIN_CAP:
        idx = []
        per = SVM_TRAIN_CAP // len(np.unique(y_tr))
        for c in np.unique(y_tr):
            ci = np.where(y_tr == c)[0]
            idx += list(rng.choice(ci, size=min(per, len(ci)), replace=False))
        idx = np.array(idx)
        S_tr, y_tr = S_tr[idx], y_tr[idx]
    sc = StandardScaler().fit(S_tr)
    Ztr, Zte = sc.transform(S_tr), sc.transform(S_te)
    # inner split for (C, gamma)
    inner, val = [], []
    for c in np.unique(y_tr):
        ci = np.where(y_tr == c)[0]; rng.shuffle(ci)
        cut = max(1, int(0.75 * len(ci))); inner += list(ci[:cut]); val += list(ci[cut:])
    inner, val = np.array(inner), np.array(val)
    best, bf = (1.0, "scale"), -1.0
    for C in (1.0, 10.0):
        for gam in ("scale", 0.1):
            clf = SVC(C=C, gamma=gam, cache_size=500).fit(Ztr[inner], y_tr[inner])
            f = _f1(y_tr[val], clf.predict(Ztr[val]))
            if f > bf:
                best, bf = (C, gam), f
    clf = SVC(C=best[0], gamma=best[1], cache_size=500).fit(Ztr, y_tr)
    return clf.predict(Zte), best


def _rf(S_tr, y_tr, S_te, seed):
    clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
    clf.fit(S_tr, y_tr)
    return clf.predict(S_te)


def _hgb(S_tr, y_tr, S_te, seed):
    clf = HistGradientBoostingClassifier(random_state=seed)
    clf.fit(S_tr, y_tr)
    return clf.predict(S_te)


def r2_strong():
    out = {}
    for name in DATASETS:
        S, y, g = load(name)
        sp = splits_for(g)
        c2f, svmf, rff, hgbf = [], [], [], []
        for k, (tr, te) in enumerate(sp):
            ztr, zte = c2_kunchenko_mahalanobis(S[tr], y[tr], S[te], ridge=1e-2)
            c2f.append(_f1(y[te], _fit_lr_head(ztr, y[tr], zte)))
            yp_svm, _ = _svm_rbf(S[tr], y[tr], S[te], SEED + k)
            svmf.append(_f1(y[te], yp_svm))
            rff.append(_f1(y[te], _rf(S[tr], y[tr], S[te], SEED + k)))
            hgbf.append(_f1(y[te], _hgb(S[tr], y[tr], S[te], SEED + k)))
        out[name] = dict(
            C2_mean=float(np.mean(c2f)),
            SVM_RBF=dict(mean=float(np.mean(svmf)), **_paired(c2f, svmf),
                         note=f"train capped at {SVM_TRAIN_CAP} stratified"),
            RandomForest=dict(mean=float(np.mean(rff)), **_paired(c2f, rff)),
            HistGB=dict(mean=float(np.mean(hgbf)), **_paired(c2f, hgbf)),
        )
        print(f"[R2 strong] {name:7s} C2={np.mean(c2f):.4f} "
              f"SVM={np.mean(svmf):.4f} RF={np.mean(rff):.4f} HGB={np.mean(hgbf):.4f}",
              flush=True)
    (OUT / "R2_strong_baselines.json").write_text(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------- #
# R3  GAM-head knot sensitivity (inner-split tuned)
# --------------------------------------------------------------------------- #
def _gam_predict(D2_tr, y_tr, D2_te, n_knots):
    spl = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)
    sc = StandardScaler()
    Phi_tr = sc.fit_transform(spl.fit_transform(np.log(D2_tr + 1e-9)))
    Phi_te = sc.transform(spl.transform(np.log(D2_te + 1e-9)))
    clf = LogisticRegression(max_iter=2000, n_jobs=1).fit(Phi_tr, y_tr)
    return clf.predict(Phi_te)


def _gam_tuned(S_tr, y_tr, S_te, seed, knot_grid=(3, 5, 8)):
    """GAM head with n_knots chosen on a stratified inner split."""
    D2_tr, D2_te, _ = per_class_mahalanobis(S_tr, y_tr, S_te, ridge=1e-2)
    rng = np.random.default_rng(seed)
    inner, val = [], []
    for c in np.unique(y_tr):
        ci = np.where(y_tr == c)[0]; rng.shuffle(ci)
        cut = max(1, int(0.75 * len(ci))); inner += list(ci[:cut]); val += list(ci[cut:])
    inner, val = np.array(inner), np.array(val)
    best, bf = knot_grid[0], -1.0
    for nk in knot_grid:
        yp = _gam_predict(D2_tr[inner], y_tr[inner], D2_tr[val], nk)
        f = _f1(y_tr[val], yp)
        if f > bf:
            best, bf = nk, f
    return _gam_predict(D2_tr, y_tr, D2_te, best), best


def r3_gamknots():
    out = {}
    for name in DATASETS:
        S, y, g = load(name)
        sp = splits_for(g)
        c2f, g3, g5, g8, gtune, picks = [], [], [], [], [], []
        for k, (tr, te) in enumerate(sp):
            ztr, zte = c2_kunchenko_mahalanobis(S[tr], y[tr], S[te], ridge=1e-2)
            c2f.append(_f1(y[te], _fit_lr_head(ztr, y[tr], zte)))
            D2_tr, D2_te, _ = per_class_mahalanobis(S[tr], y[tr], S[te], ridge=1e-2)
            g3.append(_f1(y[te], _gam_predict(D2_tr, y[tr], D2_te, 3)))
            g5.append(_f1(y[te], _gam_predict(D2_tr, y[tr], D2_te, 5)))
            g8.append(_f1(y[te], _gam_predict(D2_tr, y[tr], D2_te, 8)))
            yp, nk = _gam_tuned(S[tr], y[tr], S[te], SEED + k)
            gtune.append(_f1(y[te], yp)); picks.append(int(nk))
        out[name] = dict(
            C2_mean=float(np.mean(c2f)),
            GAM_k3=dict(mean=float(np.mean(g3)), **_paired(c2f, g3)),
            GAM_k5=dict(mean=float(np.mean(g5)), **_paired(c2f, g5)),
            GAM_k8=dict(mean=float(np.mean(g8)), **_paired(c2f, g8)),
            GAM_tuned=dict(mean=float(np.mean(gtune)), **_paired(c2f, gtune),
                           knot_picks=picks),
        )
        print(f"[R3 gamknots] {name:7s} C2={np.mean(c2f):.4f} k3={np.mean(g3):.4f} "
              f"k5={np.mean(g5):.4f} k8={np.mean(g8):.4f} tuned={np.mean(gtune):.4f} "
              f"picks={picks}", flush=True)
    (OUT / "R3_gam_knots.json").write_text(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------- #
# R4  n_c sweep on CWRU-10 (non-HAR generality of the crossover)
# --------------------------------------------------------------------------- #
def _qda_predict(S_tr, y_tr, S_te):
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
    sc = StandardScaler().fit(S_tr)
    try:
        qda = QuadraticDiscriminantAnalysis(reg_param=0.05).fit(sc.transform(S_tr), y_tr)
    except Exception:
        return None
    d = S_tr.shape[1]
    if min(np.bincount(y_tr)) <= d:   # QDA undefined-ish in n_c<d
        return None
    return qda.predict(sc.transform(S_te))


def r4_nc_cwru(n_splits=5):
    S, y, g = load("cwru10")
    classes = np.unique(y)
    rng = np.random.default_rng(SEED)
    nc_grid = [50, 100, 200, 400, 800, 1600]
    sp = splits_for(g, n=n_splits)
    rows = []
    for nc in nc_grid:
        c2f, qf, lf, dqda, dlr, qfail = [], [], [], [], [], 0
        for tr, te in sp:
            keep = []
            for c in classes:
                idx = tr[y[tr] == c]
                if len(idx) > nc:
                    idx = rng.choice(idx, size=nc, replace=False)
                keep.append(idx)
            ts = np.concatenate(keep)
            ztr, zte = c2_kunchenko_mahalanobis(S[ts], y[ts], S[te], ridge=1e-2)
            fc2 = _f1(y[te], _fit_lr_head(ztr, y[ts], zte))
            fl = _f1(y[te], _fit_lr_head(S[ts], y[ts], S[te]))  # LR on raw descriptors
            c2f.append(fc2); lf.append(fl); dlr.append(fc2 - fl)
            yp_q = _qda_predict(S[ts], y[ts], S[te])
            if yp_q is not None:
                fq = _f1(y[te], yp_q); qf.append(fq); dqda.append(fc2 - fq)
            else:
                qfail += 1
        rows.append(dict(n_c=nc, d=int(S.shape[1]),
                         c2_f1=float(np.mean(c2f)), lr_f1=float(np.mean(lf)),
                         qda_f1=(float(np.mean(qf)) if qf else None),
                         delta_c2_qda=(float(np.mean(dqda)) if dqda else None),
                         delta_c2_lr=float(np.mean(dlr)), qda_failed_splits=qfail))
        print(f"[R4 nc_cwru] n_c={nc:>4} C2={np.mean(c2f):.4f} "
              f"d(C2-QDA)={'%.4f'%np.mean(dqda) if dqda else 'NA':>7} "
              f"d(C2-LR)={np.mean(dlr):+.4f}", flush=True)
    res = dict(dataset="CWRU-10", n_splits=n_splits, d=int(S.shape[1]), n_c_sweep=rows)
    (OUT / "R4_nc_cwru.json").write_text(json.dumps(res, indent=2))
    return res


# --------------------------------------------------------------------------- #
# R5  Wilson-Hilferty: within-class D^2 vs log D^2 normality
# --------------------------------------------------------------------------- #
def r5_wh():
    out = {}
    rng = np.random.default_rng(SEED)
    for name in DATASETS:
        S, y, g = load(name)
        tr, te = grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED)
        # raw per-class D^2 of own-class test points (the matched-class distance)
        D2_tr, D2_te, classes = per_class_mahalanobis(S[tr], y[tr], S[te], ridge=1e-2)
        d2_own, logd2_own = [], []
        for ci, c in enumerate(classes):
            v = D2_te[y[te] == c, ci]
            v = v[v > 0]
            d2_own.append(v); logd2_own.append(np.log(v))
        d2_own = np.concatenate(d2_own); logd2_own = np.concatenate(logd2_own)

        def _stats(arr):
            a = arr.copy()
            if len(a) > 5000:
                a = rng.choice(a, size=5000, replace=False)
            try:
                nt = float(sps.normaltest(a).statistic)
            except Exception:
                nt = None
            return dict(n=int(len(arr)), skew=float(sps.skew(arr)),
                        excess_kurtosis=float(sps.kurtosis(arr)),
                        dagostino_stat=nt)
        out[name] = dict(raw_D2=_stats(d2_own), log_D2=_stats(logd2_own),
                         d=int(S.shape[1]))
        print(f"[R5 wh] {name:7s} raw: skew={sps.skew(d2_own):+.2f} "
              f"exkurt={sps.kurtosis(d2_own):+.2f} | "
              f"log: skew={sps.skew(logd2_own):+.2f} exkurt={sps.kurtosis(logd2_own):+.2f}",
              flush=True)
    (OUT / "R5_wilson_hilferty.json").write_text(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------- #
# R6  Ghosh18 Spearman rho bootstrap CI
# --------------------------------------------------------------------------- #
def r6_ghoshboot(B=10000):
    rows = json.loads((_HERE.parent / "results" / "ghosh18" / "results.json").read_text())["rows"]
    names = list(rows.keys())
    x = np.array([rows[n]["log2_nc_d"] for n in names])
    gap = np.array([rows[n]["LMD"] - rows[n]["C2"] for n in names])  # positive => C2 better
    rho0 = float(sps.spearmanr(x, gap).statistic)
    rng = np.random.default_rng(SEED)
    n = len(x)
    boot = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(x[idx])) < 3:
            boot[b] = np.nan; continue
        boot[b] = sps.spearmanr(x[idx], gap[idx]).statistic
    boot = boot[~np.isnan(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    res = dict(n_datasets=n, spearman_rho=rho0, ci95=[float(lo), float(hi)],
               boot_B=int(len(boot)), frac_positive=float((boot > 0).mean()),
               datasets=names)
    (OUT / "R6_ghosh_bootstrap.json").write_text(json.dumps(res, indent=2))
    print(f"[R6 ghoshboot] rho={rho0:.3f} 95%CI=[{lo:.3f},{hi:.3f}] "
          f"P(rho>0)={(boot>0).mean():.3f}", flush=True)
    return res


def main():
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        which = sys.argv[1:] or ["R1", "R2", "R3", "R4", "R5", "R6"]
        if "R1" in which: r1_lambda()
        if "R2" in which: r2_strong()
        if "R3" in which: r3_gamknots()
        if "R4" in which: r4_nc_cwru()
        if "R5" in which: r5_wh()
        if "R6" in which: r6_ghoshboot()
    print(f"\nDONE {','.join(which)} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
