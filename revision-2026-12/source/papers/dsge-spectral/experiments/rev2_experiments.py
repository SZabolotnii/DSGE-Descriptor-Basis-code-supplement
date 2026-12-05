"""Second-round revision experiments (2026-12-04), answering the Measurement
referee reports on MEAS-D-26-15385. Cache-driven, leakage-safe, seed 2026.
One JSON per experiment under results/revision_2026-12-04/.

  R7 ladder   (Reviewer 4, comment 4: "which design choice -- the log transform,
              the learned head, or their combination -- is responsible?")
              The capacity ladder with the rung the manuscript lacks:
                argmin D^2  ->  QDA  ->  linear head on raw D^2  ->  linear head
                on log D^2 (DB-MSED).
              (a) full n_c, four datasets, 15 grouped splits, paired deltas;
              (b) samples-per-class sweeps on UCI HAR and CWRU-10 (5 splits),
                  same subsampling protocol as theory_refine.py / R4.
              This is test T1 of review/MECHANISM_STATUS_2026-08-23.md, whose
              refutation conditions were written down before the run.
  R8 dsmall   Test T2 of the same note: a d-sweep on UCI HAR at SMALL n_c
              (the existing d-sweep ran at full n_c, where it cannot
              discriminate). d in {11, 30, 60, 99}, n_c in {100, 200}.
  R9 unc      (Reviewer 4, comment 3; Reviewer 1, comment 3; Reviewer 5)
              Numerical illustration of Proposition 6.1 under a DECLARED
              isotropic descriptor-uncertainty budget U_s = sigma_m^2 I on the
              standardized descriptors. Not a calibration result: the budget is
              assumed, the propagation is what is checked.
              (i)   class-dependent bias tr(F_c^-1 U_s), closed form;
              (ii)  Monte Carlo check of eqs. (5)-(7) on held-out records;
              (iii) decision-level effect: macro-F1 and label-flip rate on
                    perturbed test records for lambda = 1e-2 (the tuned value),
                    lambda = sigma_m^2 (the design rule) and a head trained on
                    equally perturbed records (matched reference).

All heads mirror the manuscript: features -> StandardScaler -> multinomial
LogisticRegression at default L2.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import stats as sps
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
_TOOLKIT = _HERE.parents[2] / "infra" / "dsge-toolkit" / "scripts"
sys.path.insert(0, str(_TOOLKIT))

from splits import grouped_split  # noqa: E402
from stats_basis import c2_kunchenko_mahalanobis  # noqa: E402

SEED = 2026
N_SPLITS = 15
RIDGE = 1e-2
CACHE = _HERE.parent / "results" / "revision_2026-06-12" / "cache"
OUT = _HERE.parent / "results" / "revision_2026-12-04"
OUT.mkdir(parents=True, exist_ok=True)
DATASETS = ["rf_2g", "rf_5g", "cwru10", "har"]


def load(name):
    z = np.load(CACHE / f"{name}.npz")
    return z["S"], z["y"], z["g"]


def _f1(yt, yp):
    return float(f1_score(yt, yp, average="macro"))


def _wilcoxon(a, b):
    d = np.asarray(a) - np.asarray(b)
    if len(set(np.round(d, 12))) <= 1:
        return None
    return float(sps.wilcoxon(a, b).pvalue)


def _paired(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    return dict(a_mean=float(a.mean()), b_mean=float(b.mean()),
                delta_mean=float(d.mean()), delta_std=float(d.std()),
                delta_min=float(d.min()), delta_max=float(d.max()),
                a_wins=int((d > 0).sum()), n=int(len(d)),
                wilcoxon_p=_wilcoxon(a, b))


# --------------------------------------------------------------------------- #
# the metric, kept explicit so R9 can perturb descriptors after standardization
# --------------------------------------------------------------------------- #
class Metric:
    """Per-class Tikhonov Mahalanobis metric on standardized descriptors."""

    def __init__(self, S_tr, y_tr, ridge=RIDGE):
        self.classes = np.unique(y_tr)
        self.sc = StandardScaler().fit(S_tr)
        Z = self.sc.transform(S_tr)
        d = Z.shape[1]
        self.mus, self.Finvs = [], []
        for c in self.classes:
            Zc = Z[y_tr == c]
            self.mus.append(Zc.mean(0))
            self.Finvs.append(np.linalg.inv(np.cov(Zc, rowvar=False) + ridge * np.eye(d)))

    def z(self, S):
        return self.sc.transform(S)

    def d2_from_z(self, Z):
        out = np.empty((Z.shape[0], len(self.classes)))
        for ci, (mu, A) in enumerate(zip(self.mus, self.Finvs)):
            u = Z - mu
            out[:, ci] = np.einsum("ni,ij,nj->n", u, A, u)
        return out

    def d2(self, S):
        return self.d2_from_z(self.z(S))


class Head:
    """StandardScaler -> multinomial logistic regression on a feature matrix."""

    def __init__(self, X_tr, y_tr):
        self.sc = StandardScaler().fit(X_tr)
        self.clf = LogisticRegression(max_iter=2000, n_jobs=1).fit(self.sc.transform(X_tr), y_tr)
        self.converged = bool(np.all(self.clf.n_iter_ < 2000))

    def predict(self, X):
        return self.clf.predict(self.sc.transform(X))


def _log(D2):
    return np.log(D2 + 1e-9)


def _qda(S_tr, y_tr, S_te):
    """QDA exactly as in theory_refine.py / R4; None where n_c <= d."""
    if min(np.bincount(y_tr)[np.unique(y_tr)]) <= S_tr.shape[1]:
        return None
    sc = StandardScaler().fit(S_tr)
    try:
        q = QuadraticDiscriminantAnalysis(reg_param=0.05).fit(sc.transform(S_tr), y_tr)
    except Exception:
        return None
    return q.predict(sc.transform(S_te))


def ladder_scores(S_tr, y_tr, S_te, y_te):
    """macro-F1 of every rung on one train/test pair."""
    m = Metric(S_tr, y_tr)
    D_tr, D_te = m.d2(S_tr), m.d2(S_te)
    out = {}
    out["argmin"] = _f1(y_te, m.classes[np.argmin(D_te, axis=1)])
    yq = _qda(S_tr, y_tr, S_te)
    out["qda"] = _f1(y_te, yq) if yq is not None else None
    h_lin = Head(D_tr, y_tr)
    out["lin_D"] = _f1(y_te, h_lin.predict(D_te))
    out["lin_D_converged"] = h_lin.converged
    h_log = Head(_log(D_tr), y_tr)
    out["lin_logD"] = _f1(y_te, h_log.predict(_log(D_te)))
    return out


# --------------------------------------------------------------------------- #
# R7  capacity ladder with the missing rung (T1)
# --------------------------------------------------------------------------- #
def r7_ladder():
    res = {"full_nc": {}, "nc_sweep": {}}
    # (a) full n_c, 15 splits
    for name in DATASETS:
        S, y, g = load(name)
        # sanity: the explicit metric reproduces the toolkit routine
        tr, te = grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED)
        ref_tr, ref_te = c2_kunchenko_mahalanobis(S[tr], y[tr], S[te], ridge=RIDGE)
        m = Metric(S[tr], y[tr])
        assert np.allclose(_log(m.d2(S[te])), ref_te, rtol=1e-8, atol=1e-8)
        rec = {k: [] for k in ("argmin", "qda", "lin_D", "lin_logD")}
        nonconv = 0
        for i in range(N_SPLITS):
            tr, te = grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED + i)
            sc = ladder_scores(S[tr], y[tr], S[te], y[te])
            for k in rec:
                rec[k].append(sc[k])
            nonconv += int(not sc["lin_D_converged"])
        gap = _paired(rec["lin_logD"], rec["qda"])
        head = _paired(rec["lin_D"], rec["qda"])
        logg = _paired(rec["lin_logD"], rec["lin_D"])
        share = (head["delta_mean"] / gap["delta_mean"]) if gap["delta_mean"] else None
        res["full_nc"][name] = dict(
            means={k: float(np.mean(v)) for k, v in rec.items()},
            stds={k: float(np.std(v)) for k, v in rec.items()},
            per_split=rec,
            dbmsed_minus_qda=gap, linD_minus_qda=head, dbmsed_minus_linD=logg,
            head_share_of_gap=share, lin_D_nonconverged_splits=nonconv)
        print(f"[R7 full] {name:7s} argmin={np.mean(rec['argmin']):.4f} "
              f"qda={np.mean(rec['qda']):.4f} linD={np.mean(rec['lin_D']):.4f} "
              f"logD={np.mean(rec['lin_logD']):.4f} | head share of gap="
              f"{share if share is None else round(share, 3)} "
              f"(logD-linD wins {logg['a_wins']}/{logg['n']}, p={logg['wilcoxon_p']})",
              flush=True)

    # (b) n_c sweeps, protocol of theory_refine.experiment_B and rev_experiments.r4
    for name, grid in (("har", [50, 100, 200, 400, 800]),
                       ("cwru10", [50, 100, 200, 400, 800, 1600])):
        S, y, g = load(name)
        classes = np.unique(y)
        rng = np.random.default_rng(SEED)
        rows = []
        for nc in grid:
            rec = {k: [] for k in ("argmin", "qda", "lin_D", "lin_logD")}
            for i in range(5):
                tr, te = grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED + i)
                keep = []
                for c in classes:
                    idx = tr[y[tr] == c]
                    if len(idx) > nc:
                        idx = rng.choice(idx, size=nc, replace=False)
                    keep.append(idx)
                ts = np.concatenate(keep)
                sc = ladder_scores(S[ts], y[ts], S[te], y[te])
                for k in rec:
                    rec[k].append(sc[k])
            q = [v for v in rec["qda"] if v is not None]
            row = dict(n_c=nc, d=int(S.shape[1]), ratio_nc_over_d=nc / S.shape[1],
                       argmin=float(np.mean(rec["argmin"])),
                       qda=(float(np.mean(q)) if q else None),
                       qda_failed_splits=5 - len(q),
                       lin_D=float(np.mean(rec["lin_D"])),
                       lin_logD=float(np.mean(rec["lin_logD"])),
                       per_split=rec)
            if len(q) == 5:
                row["delta_logD_qda"] = float(np.mean(np.array(rec["lin_logD"]) - np.array(q)))
                row["delta_linD_qda"] = float(np.mean(np.array(rec["lin_D"]) - np.array(q)))
            row["delta_logD_linD"] = float(np.mean(np.array(rec["lin_logD"]) - np.array(rec["lin_D"])))
            rows.append(row)
            print(f"[R7 sweep] {name:7s} n_c={nc:>4} argmin={row['argmin']:.4f} "
                  f"qda={row['qda'] if row['qda'] is None else round(row['qda'], 4)} "
                  f"linD={row['lin_D']:.4f} logD={row['lin_logD']:.4f}", flush=True)
        res["nc_sweep"][name] = rows
    (OUT / "R7_ladder.json").write_text(json.dumps(res, indent=2))
    return res


# --------------------------------------------------------------------------- #
# R8  d-sweep at small n_c on HAR (T2)
# --------------------------------------------------------------------------- #
def r8_dsmall():
    S, y, g = load("har")
    classes = np.unique(y)
    rows = []
    for nc in (100, 200):
        rng = np.random.default_rng(SEED)
        for d in (11, 30, 60, 99):
            rec = {k: [] for k in ("qda", "lin_D", "lin_logD")}
            for i in range(5):
                tr, te = grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED + i)
                keep = []
                for c in classes:
                    idx = tr[y[tr] == c]
                    if len(idx) > nc:
                        idx = rng.choice(idx, size=nc, replace=False)
                    keep.append(idx)
                ts = np.concatenate(keep)
                F = [float(sps.f_oneway(*[S[ts][y[ts] == c, j] for c in classes]).statistic)
                     for j in range(S.shape[1])]
                top = np.argsort(np.nan_to_num(F))[::-1][:d]
                sc = ladder_scores(S[ts][:, top], y[ts], S[te][:, top], y[te])
                for k in rec:
                    rec[k].append(sc[k])
            q = [v for v in rec["qda"] if v is not None]
            row = dict(n_c=nc, d=d, ratio_nc_over_d=nc / d,
                       qda=(float(np.mean(q)) if q else None), qda_failed_splits=5 - len(q),
                       lin_D=float(np.mean(rec["lin_D"])), lin_logD=float(np.mean(rec["lin_logD"])))
            if len(q) == 5:
                row["delta_logD_qda"] = float(np.mean(np.array(rec["lin_logD"]) - np.array(q)))
            row["delta_logD_linD"] = float(np.mean(np.array(rec["lin_logD"]) - np.array(rec["lin_D"])))
            rows.append(row)
            print(f"[R8 dsmall] n_c={nc} d={d:>2} qda={row['qda']} logD={row['lin_logD']:.4f} "
                  f"d(logD-QDA)={row.get('delta_logD_qda')}", flush=True)
    res = dict(dataset="UCI HAR", n_splits=5, rows=rows)
    (OUT / "R8_dsmall.json").write_text(json.dumps(res, indent=2))
    return res


# --------------------------------------------------------------------------- #
# R9  numerical illustration of Proposition 6.1 (declared isotropic budget)
# --------------------------------------------------------------------------- #
def r9_unc(n_rec=400, n_mc=400, n_splits=5):
    sig2_grid = [1e-4, 1e-3, 1e-2, 1e-1]
    out = {}
    for name in DATASETS:
        S, y, g = load(name)
        rng = np.random.default_rng(SEED)
        d = S.shape[1]
        ds = dict(d=int(d), budgets={})

        # ---- (i)+(ii) on the first split ---------------------------------- #
        tr, te = grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED)
        m = Metric(S[tr], y[tr])
        Z_te = m.z(S[te])
        pick = rng.choice(len(te), size=min(n_rec, len(te)), replace=False)
        Z0, y0 = Z_te[pick], y[te][pick]
        D0 = m.d2_from_z(Z0)                                   # (n_rec, C)
        tr_Finv = np.array([np.trace(A) for A in m.Finvs])     # tr(F_c^-1)
        own = np.array([int(np.where(m.classes == c)[0][0]) for c in y0])
        ds["tr_Finv_per_class"] = [float(v) for v in tr_Finv]
        ds["median_own_class_D2_clean"] = float(np.median(D0[np.arange(len(own)), own]))

        for s2 in sig2_grid:
            b = dict(sigma_m2=s2)
            bias = s2 * tr_Finv                                # eq. (5), per class
            b["bias_per_class"] = [float(v) for v in bias]
            b["bias_min"], b["bias_max"] = float(bias.min()), float(bias.max())
            b["bias_max_over_min"] = float(bias.max() / bias.min())
            b["bias_over_median_own_D2"] = [float(bias.min() / ds["median_own_class_D2_clean"]),
                                            float(bias.max() / ds["median_own_class_D2_clean"])]
            # Monte Carlo: delta ~ N(0, s2 I) on the standardized descriptors
            delta = rng.normal(0.0, np.sqrt(s2), size=(n_mc,) + Z0.shape)
            mean_ratio, var_ratio, ulog_ratio = [], [], []
            for ci, (mu, A) in enumerate(zip(m.mus, m.Finvs)):
                u0 = Z0 - mu                                   # (n_rec, d)
                u = u0[None] + delta                           # (n_mc, n_rec, d)
                D = np.einsum("mni,ij,mnj->mn", u, A, u)       # (n_mc, n_rec)
                shift_mc = D.mean(0) - D0[:, ci]
                Au0 = u0 @ A
                var_cf = 4 * s2 * np.einsum("ni,ni->n", Au0, Au0) + 2 * s2 ** 2 * np.trace(A @ A)
                ulog_cf = np.sqrt(var_cf) / (D0[:, ci] + bias[ci])
                mean_ratio.append(float(shift_mc.mean() / bias[ci]))
                var_ratio.append(float(np.median(D.var(0, ddof=1) / var_cf)))
                sel = own == ci                                # own-class records only
                if sel.any():
                    ulog_ratio.append(float(np.median(np.log(D[:, sel]).std(0, ddof=1) / ulog_cf[sel])))
                    b.setdefault("u_logD_own_closed_form_median", []).append(float(np.median(ulog_cf[sel])))
            b["mc_over_closed_form_mean_shift"] = [float(min(mean_ratio)), float(max(mean_ratio))]
            b["mc_over_closed_form_variance"] = [float(min(var_ratio)), float(max(var_ratio))]
            b["mc_over_closed_form_u_logD_own"] = [float(min(ulog_ratio)), float(max(ulog_ratio))]
            b["u_logD_own_closed_form_median"] = [float(min(b["u_logD_own_closed_form_median"])),
                                                  float(max(b["u_logD_own_closed_form_median"]))]
            ds["budgets"][f"{s2:g}"] = b

        # ---- (iii) decision-level, n_splits grouped splits ---------------- #
        dec = {f"{s2:g}": dict(f1_clean=[], f1_fixed=[], f1_rule=[], f1_matched=[],
                               flip_fixed=[], share_rho=[]) for s2 in sig2_grid}
        for i in range(n_splits):
            tr, te = grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED + i)
            mf = Metric(S[tr], y[tr], ridge=RIDGE)
            Ztr, Zte = mf.z(S[tr]), mf.z(S[te])
            hf = Head(_log(mf.d2_from_z(Ztr)), y[tr])
            yp_clean = hf.predict(_log(mf.d2_from_z(Zte)))
            trF = np.array([np.trace(A) for A in mf.Finvs])
            for s2 in sig2_grid:
                r = dec[f"{s2:g}"]
                e_te = rng.normal(0.0, np.sqrt(s2), size=Zte.shape)
                e_tr = rng.normal(0.0, np.sqrt(s2), size=Ztr.shape)
                # fixed lambda = 1e-2, model fitted on clean records
                yp = hf.predict(_log(mf.d2_from_z(Zte + e_te)))
                r["f1_clean"].append(_f1(y[te], yp_clean))
                r["f1_fixed"].append(_f1(y[te], yp))
                r["flip_fixed"].append(float(np.mean(yp != yp_clean)))
                share_c = np.array([np.mean(yp_clean == c) for c in mf.classes])
                share_n = np.array([np.mean(yp == c) for c in mf.classes])
                rho = sps.spearmanr(trF, share_n - share_c).statistic
                r["share_rho"].append(float(rho) if np.isfinite(rho) else None)
                # design rule lambda = sigma_m^2, still fitted on clean records
                mr = _MetricZ(Ztr, y[tr], ridge=s2)
                hr = Head(_log(mr.d2_from_z(Ztr)), y[tr])
                r["f1_rule"].append(_f1(y[te], hr.predict(_log(mr.d2_from_z(Zte + e_te)))))
                # matched reference: fitted on equally perturbed records
                mm = _MetricZ(Ztr + e_tr, y[tr], ridge=RIDGE)
                hm = Head(_log(mm.d2_from_z(Ztr + e_tr)), y[tr])
                r["f1_matched"].append(_f1(y[te], hm.predict(_log(mm.d2_from_z(Zte + e_te)))))
        ds["decision"] = {}
        for k, r in dec.items():
            rho = [v for v in r["share_rho"] if v is not None]
            ds["decision"][k] = dict(
                f1_clean=float(np.mean(r["f1_clean"])), f1_fixed_lambda=float(np.mean(r["f1_fixed"])),
                f1_rule_lambda=float(np.mean(r["f1_rule"])), f1_matched=float(np.mean(r["f1_matched"])),
                rule_minus_fixed=_paired(r["f1_rule"], r["f1_fixed"]),
                label_flip_rate_fixed=float(np.mean(r["flip_fixed"])),
                spearman_trFinv_vs_share_change=(float(np.mean(rho)) if rho else None),
                per_split=r)
            print(f"[R9 unc] {name:7s} s2={k:>6} bias[{ds['budgets'][k]['bias_min']:.3g},"
                  f"{ds['budgets'][k]['bias_max']:.3g}] MCmean={ds['budgets'][k]['mc_over_closed_form_mean_shift']} "
                  f"F1 clean={np.mean(r['f1_clean']):.4f} fixed={np.mean(r['f1_fixed']):.4f} "
                  f"rule={np.mean(r['f1_rule']):.4f} matched={np.mean(r['f1_matched']):.4f} "
                  f"flip={np.mean(r['flip_fixed']):.4f}", flush=True)
        out[name] = ds
    (OUT / "R9_uncertainty.json").write_text(json.dumps(out, indent=2))
    return out


class _MetricZ(Metric):
    """Metric fitted on already-standardized descriptors (no second scaling)."""

    def __init__(self, Z_tr, y_tr, ridge=RIDGE):
        self.classes = np.unique(y_tr)
        d = Z_tr.shape[1]
        self.mus, self.Finvs = [], []
        for c in self.classes:
            Zc = Z_tr[y_tr == c]
            self.mus.append(Zc.mean(0))
            self.Finvs.append(np.linalg.inv(np.cov(Zc, rowvar=False) + ridge * np.eye(d)))


# --------------------------------------------------------------------------- #
# R9b  the same budget, with the closed-form bias of eq. (5) subtracted
# --------------------------------------------------------------------------- #
def r9b_debias(n_splits=5):
    """Does eq. (5) do work? Records measured with descriptor uncertainty
    sigma_m^2 I are scored by a model fitted on clean records; the score is used
    as measured, or with tr(F_c^-1 U_s) subtracted first."""
    sig2_grid = [1e-3, 1e-2, 1e-1]
    out = {}
    for name in DATASETS:
        S, y, g = load(name)
        rng = np.random.default_rng(SEED + 1)
        rec = {f"{s2:g}": dict(fixed=[], fixed_debiased=[], rule=[], rule_debiased=[],
                               matched=[], clipped=[]) for s2 in sig2_grid}
        for i in range(n_splits):
            tr, te = grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED + i)
            mf = Metric(S[tr], y[tr], ridge=RIDGE)
            Ztr, Zte = mf.z(S[tr]), mf.z(S[te])
            hf = Head(_log(mf.d2_from_z(Ztr)), y[tr])
            trF = np.array([np.trace(A) for A in mf.Finvs])
            for s2 in sig2_grid:
                r = rec[f"{s2:g}"]
                e_te = rng.normal(0.0, np.sqrt(s2), size=Zte.shape)
                e_tr = rng.normal(0.0, np.sqrt(s2), size=Ztr.shape)
                D = mf.d2_from_z(Zte + e_te)
                r["fixed"].append(_f1(y[te], hf.predict(_log(D))))
                Dd = D - s2 * trF
                r["clipped"].append(float(np.mean(Dd <= 1e-3)))
                r["fixed_debiased"].append(_f1(y[te], hf.predict(_log(np.maximum(Dd, 1e-3)))))
                mr = _MetricZ(Ztr, y[tr], ridge=max(s2, RIDGE))        # ridge as a floor
                hr = Head(_log(mr.d2_from_z(Ztr)), y[tr])
                Dr = mr.d2_from_z(Zte + e_te)
                trR = np.array([np.trace(A) for A in mr.Finvs])
                r["rule"].append(_f1(y[te], hr.predict(_log(Dr))))
                r["rule_debiased"].append(_f1(y[te], hr.predict(_log(np.maximum(Dr - s2 * trR, 1e-3)))))
                mm = _MetricZ(Ztr + e_tr, y[tr], ridge=RIDGE)
                hm = Head(_log(mm.d2_from_z(Ztr + e_tr)), y[tr])
                r["matched"].append(_f1(y[te], hm.predict(_log(mm.d2_from_z(Zte + e_te)))))
        out[name] = {k: dict({a: float(np.mean(v)) for a, v in r.items()},
                             debias_minus_fixed=_paired(r["fixed_debiased"], r["fixed"]),
                             rule_debias_minus_rule=_paired(r["rule_debiased"], r["rule"]),
                             per_split=r) for k, r in rec.items()}
        for k, r in rec.items():
            print(f"[R9b debias] {name:7s} s2={k:>5} fixed={np.mean(r['fixed']):.4f} "
                  f"fixed+debias={np.mean(r['fixed_debiased']):.4f} floor={np.mean(r['rule']):.4f} "
                  f"floor+debias={np.mean(r['rule_debiased']):.4f} matched={np.mean(r['matched']):.4f} "
                  f"clipped={np.mean(r['clipped']):.3f}", flush=True)
    (OUT / "R9b_debias.json").write_text(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------- #
# R10  cross-fitted head: is the small-n_c penalty in-sample distance optimism?
# --------------------------------------------------------------------------- #
def _oof_d2(Z_tr, y_tr, g_tr, n_folds=5):
    """Out-of-fold per-class distances on the training records: the metric that
    scores a record never saw that record's group."""
    from sklearn.model_selection import GroupKFold
    classes = np.unique(y_tr)
    D = np.full((Z_tr.shape[0], len(classes)), np.nan)
    k = min(n_folds, len(np.unique(g_tr)))
    for fit_idx, hold_idx in GroupKFold(n_splits=k).split(Z_tr, y_tr, g_tr):
        if len(np.unique(y_tr[fit_idx])) < len(classes):
            return None
        if min(np.bincount(y_tr[fit_idx])[classes]) < 3:
            return None
        m = _MetricZ(Z_tr[fit_idx], y_tr[fit_idx])
        D[hold_idx] = m.d2_from_z(Z_tr[hold_idx])
    return D


def crossfit_scores(S_tr, y_tr, g_tr, S_te, y_te):
    m = Metric(S_tr, y_tr)
    Z_tr, Z_te = m.z(S_tr), m.z(S_te)
    D_in, D_te = m.d2_from_z(Z_tr), m.d2_from_z(Z_te)
    out = dict(lin_logD=_f1(y_te, Head(_log(D_in), y_tr).predict(_log(D_te))),
               lin_D=_f1(y_te, Head(D_in, y_tr).predict(D_te)))
    yq = _qda(S_tr, y_tr, S_te)
    out["qda"] = _f1(y_te, yq) if yq is not None else None
    D_oof = _oof_d2(Z_tr, y_tr, g_tr)
    if D_oof is None:
        out["cf_logD"] = out["cf_D"] = None
    else:
        out["cf_logD"] = _f1(y_te, Head(_log(D_oof), y_tr).predict(_log(D_te)))
        out["cf_D"] = _f1(y_te, Head(D_oof, y_tr).predict(D_te))
        own = np.array([int(np.where(m.classes == c)[0][0]) for c in y_tr])
        rows = np.arange(len(y_tr))
        out["own_D2_in_sample_median"] = float(np.median(D_in[rows, own]))
        out["own_D2_out_of_fold_median"] = float(np.median(D_oof[rows, own]))
        own_te = np.array([int(np.where(m.classes == c)[0][0]) for c in y_te])
        out["own_D2_test_median"] = float(np.median(D_te[np.arange(len(y_te)), own_te]))
    return out


def r10_crossfit():
    keys = ("qda", "lin_D", "lin_logD", "cf_D", "cf_logD")
    res = {"full_nc": {}, "nc_sweep": {}}
    for name in DATASETS:
        S, y, g = load(name)
        rec = {k: [] for k in keys}
        for i in range(N_SPLITS):
            tr, te = grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED + i)
            sc = crossfit_scores(S[tr], y[tr], g[tr], S[te], y[te])
            for k in keys:
                rec[k].append(sc[k])
        res["full_nc"][name] = dict(
            means={k: float(np.mean(v)) for k, v in rec.items()},
            cf_logD_minus_logD=_paired(rec["cf_logD"], rec["lin_logD"]),
            cf_logD_minus_qda=_paired(rec["cf_logD"], rec["qda"]),
            cf_D_minus_D=_paired(rec["cf_D"], rec["lin_D"]),
            per_split=rec)
        p = res["full_nc"][name]["cf_logD_minus_logD"]
        print(f"[R10 full] {name:7s} " + " ".join(f"{k}={np.mean(rec[k]):.4f}" for k in keys)
              + f" | cf-in {p['delta_mean']:+.4f} wins {p['a_wins']}/{p['n']} p={p['wilcoxon_p']}", flush=True)
    for name, grid in (("har", [50, 100, 200, 400, 800]),
                       ("cwru10", [50, 100, 200, 400, 800, 1600])):
        S, y, g = load(name)
        classes = np.unique(y)
        rng = np.random.default_rng(SEED)            # same subsets as R7
        rows = []
        for nc in grid:
            rec = {k: [] for k in keys}
            medians = dict(inn=[], oof=[], test=[])
            for i in range(5):
                tr, te = grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED + i)
                keep = []
                for c in classes:
                    idx = tr[y[tr] == c]
                    if len(idx) > nc:
                        idx = rng.choice(idx, size=nc, replace=False)
                    keep.append(idx)
                ts = np.concatenate(keep)
                sc = crossfit_scores(S[ts], y[ts], g[ts], S[te], y[te])
                for k in keys:
                    rec[k].append(sc[k])
                if "own_D2_in_sample_median" in sc:
                    medians["inn"].append(sc["own_D2_in_sample_median"])
                    medians["oof"].append(sc["own_D2_out_of_fold_median"])
                    medians["test"].append(sc["own_D2_test_median"])
            row = dict(n_c=nc, d=int(S.shape[1]), ratio_nc_over_d=nc / S.shape[1])
            for k in keys:
                v = [x for x in rec[k] if x is not None]
                row[k] = float(np.mean(v)) if len(v) == 5 else None
                row[k + "_valid_splits"] = len(v)
            for k, v in medians.items():
                row["own_D2_median_" + k] = float(np.mean(v)) if v else None
            row["per_split"] = rec
            rows.append(row)
            print(f"[R10 sweep] {name:7s} n_c={nc:>4} " + " ".join(
                f"{k}={row[k] if row[k] is None else round(row[k], 4)}" for k in keys)
                + f" | own D2 median in/oof/test = {row['own_D2_median_inn']}/"
                  f"{row['own_D2_median_oof']}/{row['own_D2_median_test']}", flush=True)
        res["nc_sweep"][name] = rows
    (OUT / "R10_crossfit.json").write_text(json.dumps(res, indent=2))
    return res


# --------------------------------------------------------------------------- #
# R11  DroneRF: contiguous temporal hold-out instead of shuffled time-blocks
# --------------------------------------------------------------------------- #
def r11_rf_temporal():
    """(Reviewer 4, comment 6.) DroneRF has one recording session per class, so
    no split can be device- or environment-held-out. What the cache allows is a
    harder within-session split: test on a CONTIGUOUS run of time-blocks (first,
    middle or last ~30% of each class's blocks) instead of blocks drawn at
    random, so train and test are no longer interleaved in time."""
    out = {}
    for name in ("rf_2g", "rf_5g"):
        S, y, g = load(name)
        classes = np.unique(y)
        order = {c: np.sort(np.unique(g[y == c])) for c in classes}
        folds = {}
        for pos in ("first", "middle", "last"):
            test_groups = []
            for c in classes:
                gs = order[c]
                k = max(1, int(round(0.3 * len(gs))))
                start = dict(first=0, middle=(len(gs) - k) // 2, last=len(gs) - k)[pos]
                test_groups += list(gs[start:start + k])
            te = np.where(np.isin(g, test_groups))[0]
            tr = np.where(~np.isin(g, test_groups))[0]
            sc = ladder_scores(S[tr], y[tr], S[te], y[te])
            lr = _f1(y[te], Head(S[tr], y[tr]).predict(S[te]))
            folds[pos] = dict(lr=lr, qda=sc["qda"], argmin=sc["argmin"], lin_D=sc["lin_D"],
                              dbmsed=sc["lin_logD"], delta_dbmsed_qda=sc["lin_logD"] - sc["qda"],
                              delta_dbmsed_lr=sc["lin_logD"] - lr, n_train=int(len(tr)), n_test=int(len(te)))
            print(f"[R11 temporal] {name} {pos:6s} LR={lr:.4f} QDA={sc['qda']:.4f} "
                  f"argmin={sc['argmin']:.4f} DB-MSED={sc['lin_logD']:.4f} "
                  f"d(QDA)={sc['lin_logD'] - sc['qda']:+.4f} d(LR)={sc['lin_logD'] - lr:+.4f}", flush=True)
        out[name] = dict(folds=folds,
                         mean={k: float(np.mean([f[k] for f in folds.values()]))
                               for k in ("lr", "qda", "argmin", "lin_D", "dbmsed",
                                         "delta_dbmsed_qda", "delta_dbmsed_lr")},
                         groups_per_class=int(len(order[classes[0]])))
    (OUT / "R11_rf_temporal.json").write_text(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------- #
# R12  input-level propagation on the raw CWRU records (GUM Supplement 1)
# --------------------------------------------------------------------------- #
def r12_unc_input(n_mc=200, n_sub=1500):
    """Proposition 6.1 evaluated from the INPUT side on real vibration records.

    Declared budget (assumed, not taken from a calibration record): additive
    white noise on the accelerometer signal at a stated signal-to-noise ratio,
    plus a gain (sensitivity) error. The noise is propagated through the actual
    descriptor map by Monte Carlo (JCGM 101), which yields, per frame, the
    descriptor uncertainty matrix U_s and -- because the map is nonlinear -- a
    systematic shift m = E[delta] that the zero-mean premise of Proposition 6.1
    leaves out. Both closed forms are then compared with a second, independent
    set of Monte Carlo draws."""
    from run_cwru import FILE_MAP, _load_de, FS, N_FFT, HOP, K_PER_BLOCK, GUARD_FRAMES
    from features import stft_log_profile
    from h2_equal_budget import spectral_statistics_extended

    S_cache, y, g = load("cwru10")
    sigs, keeps = [], []
    for n, _ in sorted(FILE_MAP.items()):
        sig = _load_de(n)
        nf = 1 + (len(sig) - N_FFT) // HOP
        kept, pos = [], 0
        while pos + K_PER_BLOCK <= nf:
            kept += list(range(pos, pos + K_PER_BLOCK))
            pos += K_PER_BLOCK + GUARD_FRAMES
        sigs.append(sig)
        keeps.append(np.array(kept))
    offs = np.cumsum([0] + [len(k) for k in keeps])

    def descriptors(rel_sd=0.0, rng=None, gain=1.0, rows=None):
        out = []
        for fi, (sig, kept) in enumerate(zip(sigs, keeps)):
            if rows is not None:
                loc = rows[(rows >= offs[fi]) & (rows < offs[fi + 1])] - offs[fi]
                if len(loc) == 0:
                    continue
                kept = kept[loc]
            x = gain * sig
            if rel_sd > 0:
                x = x + rng.normal(0.0, rel_sd * np.sqrt(np.mean(sig ** 2)), size=sig.shape)
            out.append(stft_log_profile(x, fs=FS, n_fft=N_FFT, hop=HOP)[kept])
        return spectral_statistics_extended(np.concatenate(out, axis=0))

    S0 = descriptors()
    res = dict(rebuild_matches_cache=bool(np.allclose(S0, S_cache, rtol=1e-9, atol=1e-9)),
               rebuild_max_abs_diff=float(np.max(np.abs(S0 - S_cache))))
    assert res["rebuild_matches_cache"], res
    res["gain_error_5pct_max_abs_descriptor_change"] = float(
        np.max(np.abs(descriptors(gain=1.05) - S0)))
    # what an ideal b-bit converter spanning each record's peak corresponds to
    res["ideal_quantizer_snr_db"] = {
        str(b): float(np.median([10 * np.log10(np.mean(s ** 2) / ((2 * np.max(np.abs(s)) / 2 ** b) ** 2 / 12))
                                 for s in sigs])) for b in (8, 12, 16)}

    rng = np.random.default_rng(SEED)
    tr, te = grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED)
    m = Metric(S0[tr], y[tr])
    Ztr = m.z(S0[tr])
    head = Head(_log(m.d2_from_z(Ztr)), y[tr])
    yp_clean = head.predict(_log(m.d2(S0[te])))
    f1_clean = _f1(y[te], yp_clean)
    sub = np.sort(rng.choice(te, size=min(n_sub, len(te)), replace=False))
    Z0 = m.z(S0[sub])
    own = np.array([int(np.where(m.classes == c)[0][0]) for c in y[sub]])
    d = Z0.shape[1]
    res.update(d=int(d), n_frames_mc=int(len(sub)), n_mc=n_mc, f1_clean=f1_clean, budgets={})

    # dynamic range of the records themselves: how far below the frame's strongest
    # bin the weakest 5% of bins sit (dB) -- the depth additive noise has to reach
    dyn = []
    for sig in sigs:
        P = stft_log_profile(sig, fs=FS, n_fft=N_FFT, hop=HOP, normalise_per_frame=False)
        dyn.append(float(np.median((P.max(1) - np.percentile(P, 5, axis=1)) * 10 / np.log(10))))
    res["record_dynamic_range_db_peak_to_p05"] = dict(min=float(np.min(dyn)), median=float(np.median(dyn)),
                                                      max=float(np.max(dyn)))

    for snr in (90, 80, 70, 60, 50, 40, 30):
        rel = 10 ** (-snr / 20)
        draws = np.stack([m.z(descriptors(rel, rng, rows=sub)) for _ in range(n_mc)])   # (M, n, d)
        est, chk = draws[: n_mc // 2] - Z0, draws[n_mc // 2:]
        msys = est.mean(0)                                           # (n, d) systematic shift
        cen = est - msys
        U = np.einsum("mni,mnj->nij", cen, cen) / (est.shape[0] - 1)  # (n, d, d) per-frame U_s
        b = dict(snr_db=snr,
                 sigma_m2_isotropic_equivalent=float(np.mean(np.trace(U, axis1=1, axis2=2)) / d),
                 U_diag_mean_per_descriptor=[float(v) for v in np.mean(np.diagonal(U, axis1=1, axis2=2), 0)],
                 abs_shift_mean_per_descriptor=[float(v) for v in np.mean(np.abs(msys), 0)],
                 systematic_over_random=float(np.mean(np.sum(msys ** 2, 1)) /
                                              np.mean(np.trace(U, axis1=1, axis2=2))))
        r_zero, r_shift, r_var, r_ulog, ulog_med, rel_bias = [], [], [], [], [], []
        for ci, (mu, A) in enumerate(zip(m.mus, m.Finvs)):
            u0 = Z0 - mu
            D0 = np.einsum("ni,ij,nj->n", u0, A, u0)
            trAU = np.einsum("ij,nji->n", A, U)
            us = u0 + msys
            Ds = np.einsum("ni,ij,nj->n", us, A, us)
            uc = chk - mu
            Dmc = np.einsum("mni,ij,mnj->mn", uc, A, uc)
            shift_mc = Dmc.mean(0) - D0
            r_zero.append(float(np.sum(shift_mc) / np.sum(trAU)))
            r_shift.append(float(np.sum(shift_mc) / np.sum(Ds - D0 + trAU)))
            AU = np.einsum("ij,njk->nik", A, U)
            var_cf = 4 * np.einsum("ni,nij,jk,nk->n", us, AU, A, us) + 2 * np.einsum("nij,nji->n", AU, AU)
            r_var.append(float(np.median(Dmc.var(0, ddof=1) / var_cf)))
            sel = own == ci
            if sel.any():
                ulog = np.sqrt(var_cf[sel]) / (Ds[sel] + trAU[sel])
                r_ulog.append(float(np.median(np.log(Dmc[:, sel]).std(0, ddof=1) / ulog)))
                ulog_med.append(float(np.median(ulog)))
                rel_bias.append(float(np.median(shift_mc[sel] / D0[sel])))
        b["mc_over_prop61_mean_shift"] = [min(r_zero), max(r_zero)]
        b["mc_over_prop61_with_systematic_term"] = [min(r_shift), max(r_shift)]
        b["mc_over_closed_form_variance"] = [min(r_var), max(r_var)]
        b["mc_over_closed_form_u_logD_own"] = [min(r_ulog), max(r_ulog)]
        b["u_logD_own_median_by_class"] = [min(ulog_med), max(ulog_med)]
        b["own_class_score_inflation_median_by_class"] = [min(rel_bias), max(rel_bias)]

        # decision level: one full noisy pass over every frame
        Sn = descriptors(rel, rng)
        Zte_n = m.z(Sn[te])
        yp = head.predict(_log(m.d2_from_z(Zte_n)))
        b["f1_fixed_lambda"] = _f1(y[te], yp)
        b["label_flip_rate"] = float(np.mean(yp != yp_clean))
        Ubar = U.mean(0)                                             # budget-informed dispersion
        mb = _MetricZ(Ztr, y[tr])
        mb.Finvs = [np.linalg.inv(np.linalg.inv(A) + Ubar) for A in mb.Finvs]
        hb = Head(_log(mb.d2_from_z(Ztr)), y[tr])
        b["f1_Fc_plus_Us"] = _f1(y[te], hb.predict(_log(mb.d2_from_z(Zte_n))))
        lam = max(RIDGE, b["sigma_m2_isotropic_equivalent"])
        mi = _MetricZ(Ztr, y[tr], ridge=lam)
        hi = Head(_log(mi.d2_from_z(Ztr)), y[tr])
        b["f1_isotropic_floor"] = _f1(y[te], hi.predict(_log(mi.d2_from_z(Zte_n))))
        Ztr_n = m.z(descriptors(rel, rng)[tr])
        mm = _MetricZ(Ztr_n, y[tr])
        hm = Head(_log(mm.d2_from_z(Ztr_n)), y[tr])
        b["f1_matched"] = _f1(y[te], hm.predict(_log(mm.d2_from_z(Zte_n))))
        res["budgets"][str(snr)] = b
        print(f"[R12 input] SNR={snr} dB sigma_eq^2={b['sigma_m2_isotropic_equivalent']:.3g} "
              f"sys/rand={b['systematic_over_random']:.3g} "
              f"MC/Prop6.1={[round(v, 3) for v in b['mc_over_prop61_mean_shift']]} "
              f"MC/with-shift={[round(v, 3) for v in b['mc_over_prop61_with_systematic_term']]} "
              f"var={[round(v, 3) for v in b['mc_over_closed_form_variance']]} "
              f"ulog={[round(v, 3) for v in b['mc_over_closed_form_u_logD_own']]} "
              f"u={[round(v, 3) for v in b['u_logD_own_median_by_class']]} | F1 clean={f1_clean:.4f} "
              f"fixed={b['f1_fixed_lambda']:.4f} Fc+Us={b['f1_Fc_plus_Us']:.4f} "
              f"floor={b['f1_isotropic_floor']:.4f} matched={b['f1_matched']:.4f} "
              f"flip={b['label_flip_rate']:.3f}", flush=True)
    (OUT / "R12_uncertainty_input.json").write_text(json.dumps(res, indent=2))
    return res


# --------------------------------------------------------------------------- #
# R12b  gain (sensitivity) error on the raw CWRU records
# --------------------------------------------------------------------------- #
def r12b_gain():
    """The log-profile is mean-centred per frame, which would make the
    descriptors exactly scale-invariant were it not for the additive constant
    inside the logarithm (features._LOG_EPS). This measures what is left."""
    from run_cwru import FILE_MAP, _load_de, FS, N_FFT, HOP, K_PER_BLOCK, GUARD_FRAMES
    from features import stft_log_profile, _LOG_EPS
    from h2_equal_budget import spectral_statistics_extended

    S_cache, y, g = load("cwru10")

    def descriptors(gain):
        out = []
        for n, _ in sorted(FILE_MAP.items()):
            sig = _load_de(n)
            nf = 1 + (len(sig) - N_FFT) // HOP
            kept, pos = [], 0
            while pos + K_PER_BLOCK <= nf:
                kept += list(range(pos, pos + K_PER_BLOCK))
                pos += K_PER_BLOCK + GUARD_FRAMES
            out.append(stft_log_profile(gain * sig, fs=FS, n_fft=N_FFT, hop=HOP)[np.array(kept)])
        return spectral_statistics_extended(np.concatenate(out, axis=0))

    tr, te = grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED)
    m = Metric(S_cache[tr], y[tr])
    head = Head(_log(m.d2(S_cache[tr])), y[tr])
    yp0 = head.predict(_log(m.d2(S_cache[te])))
    res = dict(log_eps=float(_LOG_EPS), f1_clean=_f1(y[te], yp0), gains={})
    for gain in (0.5, 0.9, 0.95, 1.05, 1.1, 2.0):
        Sg = descriptors(gain)
        dz = np.abs(m.z(Sg) - m.z(S_cache))
        yp = head.predict(_log(m.d2(Sg[te])))
        res["gains"][f"{gain:g}"] = dict(
            max_abs_standardized_change=float(dz.max()),
            p99_abs_standardized_change=float(np.percentile(dz, 99)),
            median_abs_standardized_change=float(np.median(dz)),
            label_flip_rate=float(np.mean(yp != yp0)), f1=_f1(y[te], yp))
        r = res["gains"][f"{gain:g}"]
        print(f"[R12b gain] x{gain:g} max|dz|={r['max_abs_standardized_change']:.3g} "
              f"p99={r['p99_abs_standardized_change']:.3g} flip={r['label_flip_rate']:.4f} "
              f"F1={r['f1']:.4f} (clean {res['f1_clean']:.4f})", flush=True)
    (OUT / "R12b_gain.json").write_text(json.dumps(res, indent=2))
    return res


# --------------------------------------------------------------------------- #
# R13  is the QDA comparator handicapped by its own regularizer?
# --------------------------------------------------------------------------- #
def _qda_matched(m, Z_tr, y_tr, Z_te):
    """The plug-in Gaussian rule on EXACTLY the F_c that DB-MSED uses:
    argmin_c  D^2_c + log det F_c - 2 log pi_c.  The only difference from
    DB-MSED is then the decision stage."""
    D = m.d2_from_z(Z_te)
    logdet = np.array([-np.linalg.slogdet(A)[1] for A in m.Finvs])
    prior = np.array([np.mean(y_tr == c) for c in m.classes])
    return m.classes[np.argmin(D + logdet - 2 * np.log(prior), axis=1)]


def _r13_scores(S_tr, y_tr, S_te, y_te, ridge):
    m = Metric(S_tr, y_tr, ridge=ridge)
    Z_tr, Z_te = m.z(S_tr), m.z(S_te)
    D_tr, D_te = m.d2_from_z(Z_tr), m.d2_from_z(Z_te)
    return dict(dbmsed=_f1(y_te, Head(_log(D_tr), y_tr).predict(_log(D_te))),
                qda_matched=_f1(y_te, _qda_matched(m, Z_tr, y_tr, Z_te)),
                argmin=_f1(y_te, m.classes[np.argmin(D_te, axis=1)]))


def r13_qda_matched():
    res = {"full_nc": {}, "small_nc": {}}
    for name in DATASETS:
        S, y, g = load(name)
        rec = dict(dbmsed=[], qda_matched=[], argmin=[], qda_sklearn=[])
        for i in range(N_SPLITS):
            tr, te = grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED + i)
            sc = _r13_scores(S[tr], y[tr], S[te], y[te], RIDGE)
            for k, v in sc.items():
                rec[k].append(v)
            rec["qda_sklearn"].append(_f1(y[te], _qda(S[tr], y[tr], S[te])))
        res["full_nc"][name] = dict(
            means={k: float(np.mean(v)) for k, v in rec.items()},
            dbmsed_minus_qda_matched=_paired(rec["dbmsed"], rec["qda_matched"]),
            dbmsed_minus_qda_sklearn=_paired(rec["dbmsed"], rec["qda_sklearn"]),
            qda_matched_minus_qda_sklearn=_paired(rec["qda_matched"], rec["qda_sklearn"]),
            per_split=rec)
        p = res["full_nc"][name]["dbmsed_minus_qda_matched"]
        print(f"[R13 full] {name:7s} " + " ".join(f"{k}={np.mean(v):.4f}" for k, v in rec.items())
              + f" | DB-MSED - QDA(matched F_c) = {p['delta_mean']:+.4f} wins {p['a_wins']}/{p['n']} "
                f"p={p['wilcoxon_p']}", flush=True)
    for name, grid in (("har", [100, 200, 400, 800]), ("cwru10", [50, 100, 200, 400])):
        S, y, g = load(name)
        classes = np.unique(y)
        rows = []
        for nc in grid:
            rng = np.random.default_rng(SEED + nc)
            subsets = []
            for i in range(5):
                tr, te = grouped_split(len(g), groups=g, test_size=0.3, random_state=SEED + i)
                keep = []
                for c in classes:
                    idx = tr[y[tr] == c]
                    if len(idx) > nc:
                        idx = rng.choice(idx, size=nc, replace=False)
                    keep.append(idx)
                subsets.append((np.concatenate(keep), te))
            q = [_qda(S[ts], y[ts], S[te]) for ts, te in subsets]
            row = dict(n_c=nc, d=int(S.shape[1]),
                       qda_sklearn=float(np.mean([_f1(y[te], p) for p, (_, te) in zip(q, subsets)]))
                       if all(p is not None for p in q) else None, by_ridge={})
            for lam in (1e-2, 1e-1, 1.0):
                sc = [_r13_scores(S[ts], y[ts], S[te], y[te], lam) for ts, te in subsets]
                row["by_ridge"][f"{lam:g}"] = {k: float(np.mean([s[k] for s in sc])) for k in sc[0]}
            rows.append(row)
            print(f"[R13 small] {name:7s} n_c={nc:>4} QDA(sklearn)={row['qda_sklearn']} " + " | ".join(
                f"lam={k}: DB-MSED={v['dbmsed']:.4f} QDA-m={v['qda_matched']:.4f}"
                for k, v in row["by_ridge"].items()), flush=True)
        res["small_nc"][name] = rows
    (OUT / "R13_qda_matched.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    which = sys.argv[1:] or ["r7", "r8", "r9", "r9b", "r10", "r11", "r12", "r12b", "r13"]
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "r7" in which:
            r7_ladder()
        if "r8" in which:
            r8_dsmall()
        if "r9" in which:
            r9_unc()
        if "r9b" in which:
            r9b_debias()
        if "r10" in which:
            r10_crossfit()
        if "r11" in which:
            r11_rf_temporal()
        if "r12" in which:
            r12_unc_input()
        if "r12b" in which:
            r12b_gain()
        if "r13" in which:
            r13_qda_matched()
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
