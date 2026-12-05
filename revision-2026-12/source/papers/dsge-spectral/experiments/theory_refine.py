"""Refine-tests: is the C2 advantage driven by non-Gaussian BIAS (Thm B) or by
estimation VARIANCE / dimensionality (Lemma C)?

The naive cross-dataset kurtosis→Δ prediction failed (theory_check.py) because
of the saturation confound. Two cleaner tests here:

A. **Within-class (bias / Thm B, no saturation confound).** For each head-room
   dataset, one grouped split; fit C2 and QDA; per class c measure
   recall_c(C2) − recall_c(QDA) and the class's descriptor excess kurtosis.
   Pool class-points across datasets and correlate (Spearman). Positive ⇒ C2
   helps more on more non-Gaussian classes ⇒ bias mechanism.

B. **n_c and d sweeps (variance / Lemma C).** On HAR (d=99): vary samples per
   class n_c and feature dimension d; track Δ(C2−QDA) and Δ(C2−LR). Lemma C
   predicts the C2-over-QDA gap GROWS as n_c shrinks and as d grows (QDA must
   estimate O(d²) covariance params; it degrades first). Averaged over splits.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats as sps
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.preprocessing import StandardScaler

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
_TOOLKIT = Path(__file__).resolve().parents[3] / "infra" / "dsge-toolkit" / "scripts"
if str(_TOOLKIT) not in sys.path:
    sys.path.insert(0, str(_TOOLKIT))
from splits import grouped_split  # noqa: E402
from stats_basis import c2_kunchenko_mahalanobis  # noqa: E402

SEED = 2026


def _lr():
    return LogisticRegression(max_iter=2000, n_jobs=1)


def _macro_f1(yt, yp):
    return float(f1_score(yt, yp, average="macro"))


def class_excess_kurtosis(Sc):
    vals = []
    for j in range(Sc.shape[1]):
        v = Sc[:, j]; sd = v.std()
        if sd > 1e-9:
            vals.append(float((((v - v.mean()) / sd) ** 4).mean() - 3.0))
    return float(np.mean(vals))


def fit_predict_c2(S_tr, y_tr, S_te):
    c2tr, c2te = c2_kunchenko_mahalanobis(S_tr, y_tr, S_te)
    sc = StandardScaler().fit(c2tr)
    clf = _lr().fit(sc.transform(c2tr), y_tr)
    return clf.predict(sc.transform(c2te))


def fit_predict_qda(S_tr, y_tr, S_te):
    """Return QDA predictions, or None if QDA is undefined (n_c < d → singular
    class covariance). A None is itself a Lemma-C data point: QDA breaks where
    C2 stays well-posed."""
    sc = StandardScaler().fit(S_tr)
    try:
        qda = QuadraticDiscriminantAnalysis(reg_param=0.05).fit(sc.transform(S_tr), y_tr)
        return qda.predict(sc.transform(S_te))
    except np.linalg.LinAlgError:
        return None


def fit_predict_lr(S_tr, y_tr, S_te):
    sc = StandardScaler().fit(S_tr)
    clf = _lr().fit(sc.transform(S_tr), y_tr)
    return clf.predict(sc.transform(S_te))


# ---------------- builders ---------------- #

def build_datasets_for_A():
    out = {}
    from run_real import build_real_dataset
    from real_data import discover_recordings
    from h2_equal_budget import spectral_statistics_extended
    for band in ("2G", "5G"):
        ds = build_real_dataset(n_windows_per_file=200, win_samples=4096, n_fft=256,
                                hop=128, n_time_blocks=20, energy_std_thresh=0.8,
                                max_frames_per_class=5000, seed=SEED,
                                recordings=discover_recordings(band))
        out[f"RF{band}"] = (spectral_statistics_extended(ds["profiles"]), ds["y"], ds["groups"])
    from run_cwru import build_cwru_dataset
    prof, y, g, _ = build_cwru_dataset()
    out["CWRU10"] = (spectral_statistics_extended(prof), y, g)
    from run_har import build_har
    S, y, g = build_har()
    out["HAR"] = (S, y, g)
    return out


# ---------------- Experiment A ---------------- #

def experiment_A(datasets, n_splits=3):
    points = []  # (dataset, class, kurt, delta_recall)
    for name, (S, y, g) in datasets.items():
        classes = np.unique(y)
        # average per-class delta over a few splits
        acc = {c: [] for c in classes}
        kurts = {c: [] for c in classes}
        for i in range(n_splits):
            tr, te = grouped_split(S.shape[0], groups=g, test_size=0.3, random_state=SEED + i)
            yp_c2 = fit_predict_c2(S[tr], y[tr], S[te])
            yp_qda = fit_predict_qda(S[tr], y[tr], S[te])
            rc_c2 = recall_score(y[te], yp_c2, labels=classes, average=None, zero_division=0)
            rc_qda = recall_score(y[te], yp_qda, labels=classes, average=None, zero_division=0)
            for k, c in enumerate(classes):
                acc[c].append(float(rc_c2[k] - rc_qda[k]))
                kurts[c].append(class_excess_kurtosis(S[tr][y[tr] == c]))
        for c in classes:
            points.append(dict(dataset=name, cls=int(c),
                               kurt=float(np.mean(kurts[c])),
                               delta_recall=float(np.mean(acc[c]))))
    kk = np.array([p["kurt"] for p in points])
    dd = np.array([p["delta_recall"] for p in points])
    rho, p = sps.spearmanr(kk, dd)
    rho_p, p_p = sps.pearsonr(kk, dd)
    return dict(points=points, n_points=len(points),
                spearman=dict(rho=float(rho), p=float(p)),
                pearson=dict(r=float(rho_p), p=float(p_p)))


# ---------------- Experiment B ---------------- #

def experiment_B(S, y, g, n_splits=5):
    rng = np.random.default_rng(SEED)
    classes = np.unique(y)
    # n_c sweep (full d)
    nc_grid = [50, 100, 200, 400, 800]
    nc_rows = []
    for nc in nc_grid:
        d_c2_qda, d_c2_lr, c2f, qf, lf, qfail = [], [], [], [], [], 0
        for i in range(n_splits):
            tr, te = grouped_split(S.shape[0], groups=g, test_size=0.3, random_state=SEED + i)
            keep = []
            for c in classes:
                idx = tr[y[tr] == c]
                if len(idx) > nc:
                    idx = rng.choice(idx, size=nc, replace=False)
                keep.append(idx)
            tr_sub = np.concatenate(keep)
            yp_c2 = fit_predict_c2(S[tr_sub], y[tr_sub], S[te])
            yp_qda = fit_predict_qda(S[tr_sub], y[tr_sub], S[te])
            yp_lr = fit_predict_lr(S[tr_sub], y[tr_sub], S[te])
            f_c2, f_l = _macro_f1(y[te], yp_c2), _macro_f1(y[te], yp_lr)
            c2f.append(f_c2); lf.append(f_l); d_c2_lr.append(f_c2 - f_l)
            if yp_qda is not None:
                f_q = _macro_f1(y[te], yp_qda); qf.append(f_q); d_c2_qda.append(f_c2 - f_q)
            else:
                qfail += 1
        nc_rows.append(dict(n_c=nc, d=int(S.shape[1]),
                            c2_f1=float(np.mean(c2f)), lr_f1=float(np.mean(lf)),
                            qda_f1=(float(np.mean(qf)) if qf else None),
                            delta_c2_qda=(float(np.mean(d_c2_qda)) if d_c2_qda else None),
                            delta_c2_lr=float(np.mean(d_c2_lr)),
                            qda_failed_splits=qfail))
    # d sweep (full n_c)
    d_grid = [3, 5, 8, 15, 30, 60, S.shape[1]]
    d_rows = []
    for d in d_grid:
        if d > S.shape[1]:
            continue
        d_c2_qda, d_c2_lr, c2f, qf, lf, qfail = [], [], [], [], [], 0
        for i in range(n_splits):
            tr, te = grouped_split(S.shape[0], groups=g, test_size=0.3, random_state=SEED + i)
            F = []
            for j in range(S.shape[1]):
                gs = [S[tr][y[tr] == c, j] for c in classes]
                F.append(float(sps.f_oneway(*gs).statistic))
            top = np.argsort(F)[::-1][:d]
            Sd = S[:, top]
            yp_c2 = fit_predict_c2(Sd[tr], y[tr], Sd[te])
            yp_qda = fit_predict_qda(Sd[tr], y[tr], Sd[te])
            yp_lr = fit_predict_lr(Sd[tr], y[tr], Sd[te])
            f_c2, f_l = _macro_f1(y[te], yp_c2), _macro_f1(y[te], yp_lr)
            c2f.append(f_c2); lf.append(f_l); d_c2_lr.append(f_c2 - f_l)
            if yp_qda is not None:
                f_q = _macro_f1(y[te], yp_qda); qf.append(f_q); d_c2_qda.append(f_c2 - f_q)
            else:
                qfail += 1
        d_rows.append(dict(d=int(d),
                           c2_f1=float(np.mean(c2f)), lr_f1=float(np.mean(lf)),
                           qda_f1=(float(np.mean(qf)) if qf else None),
                           delta_c2_qda=(float(np.mean(d_c2_qda)) if d_c2_qda else None),
                           delta_c2_lr=float(np.mean(d_c2_lr)),
                           qda_failed_splits=qfail))
    return dict(n_c_sweep=nc_rows, d_sweep=d_rows)


def main():
    out_dir = _HERE.parent / "results" / "stats_basis"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        print(">>> building datasets for Experiment A", flush=True)
        ds = build_datasets_for_A()
        print(">>> Experiment A (within-class bias test)", flush=True)
        A = experiment_A(ds)
        print(f"A: {A['n_points']} class-points; Spearman(kurt, Δrecall) "
              f"rho={A['spearman']['rho']:+.3f} p={A['spearman']['p']:.3f}; "
              f"Pearson r={A['pearson']['r']:+.3f} p={A['pearson']['p']:.3f}")

        print(">>> Experiment B (n_c / d sweep on HAR)", flush=True)
        S, y, g = ds["HAR"]
        B = experiment_B(S, y, g)
        def _fmt(v):
            return f"{v:+.4f}" if v is not None else "QDA-undef"
        print("  n_c sweep (d=99):")
        for r in B["n_c_sweep"]:
            print(f"    n_c={r['n_c']:>4}: C2={r['c2_f1']:.3f} QDA={_fmt(r['qda_f1']) if r['qda_f1'] else 'undef'} "
                  f"Δ(C2−QDA)={_fmt(r['delta_c2_qda'])} Δ(C2−LR)={_fmt(r['delta_c2_lr'])} "
                  f"qda_fail={r['qda_failed_splits']}")
        print("  d sweep (full n_c):")
        for r in B["d_sweep"]:
            print(f"    d={r['d']:>3}: C2={r['c2_f1']:.3f} Δ(C2−QDA)={_fmt(r['delta_c2_qda'])} "
                  f"Δ(C2−LR)={_fmt(r['delta_c2_lr'])} qda_fail={r['qda_failed_splits']}")

        (out_dir / "theory_refine.json").write_text(json.dumps(
            dict(experiment_A=A, experiment_B_HAR=B), indent=2))
        print(f"Saved {out_dir / 'theory_refine.json'}")


if __name__ == "__main__":
    main()
