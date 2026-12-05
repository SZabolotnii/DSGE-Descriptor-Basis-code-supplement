"""H2 (DSGE-profile vs fixed spectral statistics) and H4 (hybrid vs position-aware).

Shared pipeline:
    1. Generate synthetic dataset (clean — no CFO).
    2. STFT to per-frame log-profile + frame-level labels and groups.
    3. Leakage-safe grouped split by signal-id.
    4. Three feature views:
         - DSGE-profile (per-class log-MSED): compare_bases over poly/frac/trig/robust.
         - Fixed spectral statistics: 5 → top-K by training ANOVA F (K = n_classes).
         - Position-aware: standardised log-profile → PCA(20).
    5. Train LogisticRegression(max_iter=2000) on each + on hybrid.
    6. bootstrap_compare for H2 (DSGE vs fixed-stat) and H4 (hybrid vs pos-aware).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats as sps
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

_TOOLKIT = Path(__file__).resolve().parents[3] / "infra" / "dsge-toolkit" / "scripts"
if str(_TOOLKIT) not in sys.path:
    sys.path.insert(0, str(_TOOLKIT))

from dsge_pipeline import run_dsge_pipeline  # noqa: E402
from kunchenko_features import DSGEFeatureExtractor  # noqa: E402
from splits import grouped_split, leakage_audit  # noqa: E402
from verify_dsge import bootstrap_compare  # noqa: E402

from synthetic import N_CLASSES, make_dataset  # noqa: E402
from features import spectral_statistics, stack_signal_profiles  # noqa: E402


BASIS_GRID = ["polynomial", "fractional", "trigonometric", "robust"]
PCA_DIM_POSITION = 20


def _classifier() -> LogisticRegression:
    return LogisticRegression(max_iter=2000, n_jobs=1)


def _accuracy_macro_f1(y_true, y_pred):
    return float(accuracy_score(y_true, y_pred)), float(f1_score(y_true, y_pred, average="macro"))


def topk_anova(stats_train: np.ndarray, y_train: np.ndarray, k: int) -> list[int]:
    classes = np.unique(y_train)
    scores = []
    for j in range(stats_train.shape[1]):
        groups = [stats_train[y_train == c, j] for c in classes]
        f_stat, _ = sps.f_oneway(*groups)
        scores.append(float(f_stat))
    order = np.argsort(scores)[::-1]
    return [int(i) for i in order[:k]]


def select_dsge_basis(
    X_train, y_train, g_train,
    X_test, y_test,
    n: int = 3, ridge: float = 0.01, seed: int = 2026,
) -> dict:
    """Select the DSGE basis on an INNER grouped validation split, then report
    each basis's outer-test number for transparency.

    Crucially the winner is chosen by *inner-validation* macro-F1 — never by
    the outer test set — so the downstream bootstrap on the frozen basis is an
    unbiased evaluation (fixes the test-set double-dipping flagged in review).
    """
    inner_tr_rel, inner_val_rel = grouped_split(
        X_train.shape[0], groups=g_train, test_size=0.25, random_state=seed + 10,
    )
    X_tri, y_tri = X_train[inner_tr_rel], y_train[inner_tr_rel]
    X_val, y_val = X_train[inner_val_rel], y_train[inner_val_rel]

    rows = []
    best = None
    for basis in BASIS_GRID:
        # Inner: fit on inner-train, score on inner-val (drives selection).
        res_inner = run_dsge_pipeline(
            X_train=X_tri, y_train=y_tri, X_test=X_val, y_test=y_val,
            basis=basis, n=n, ridge=ridge,
            standardize=True, classifier=_classifier(),
        )
        val_f1 = float(res_inner["main"].macro_f1)
        # Outer: refit on full train, score on test — REPORTED ONLY.
        res_outer = run_dsge_pipeline(
            X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
            basis=basis, n=n, ridge=ridge,
            standardize=True, classifier=_classifier(),
        )
        m = res_outer["main"]
        row = dict(
            basis=basis,
            val_macro_f1=val_f1,
            test_accuracy=float(m.accuracy),
            test_macro_f1=float(m.macro_f1),
            # alias for the toolkit's verification_report (reads `macro_f1`):
            macro_f1=float(m.macro_f1),
            feature_dim=int(m.feature_dim),
            max_cond_F=float(max(m.cond_numbers.values())) if m.cond_numbers else 0.0,
        )
        rows.append(row)
        if best is None or row["val_macro_f1"] > best["val_macro_f1"]:
            best = row
            best_main = m
    return dict(
        comparison=rows,
        best=best,
        selected_by="inner-validation macro-F1 (test numbers reported only)",
        cond_per_class={int(k): float(v) for k, v in best_main.cond_numbers.items()},
    )


def predict_with(
    feat_train: np.ndarray, y_train: np.ndarray,
    feat_test: np.ndarray,
    name: str,
):
    """Standardise → LR.fit → predict; returns y_pred, acc, f1."""
    sc = StandardScaler().fit(feat_train)
    Xt = sc.transform(feat_train)
    Xv = sc.transform(feat_test)
    clf = _classifier().fit(Xt, y_train)
    y_pred = clf.predict(Xv)
    return y_pred


def run_h2_h4(out_dir: Path | None = None,
              seed: int = 2026,
              n_per_class: int = 300,
              n_samples: int = 4096,
              n_fft: int = 256, hop: int = 128,
              snr_db: float = 20.0,
              dsge_n: int = 3, dsge_ridge: float = 0.01,
              bootstrap_R: int = 1000) -> dict:
    """Run H2 + H4 with shared train/test split. Returns combined result dict."""
    ds = make_dataset(
        n_per_class=n_per_class, n_samples=n_samples,
        snr_db=snr_db, seed=seed,
    )
    profiles, y_frame, g_frame = stack_signal_profiles(
        ds["X"], ds["y"], ds["groups"], fs=ds["fs"], n_fft=n_fft, hop=hop,
    )
    n_frames = profiles.shape[0]
    train_idx, test_idx = grouped_split(
        n_frames, groups=g_frame, test_size=0.3, random_state=seed,
    )
    audit = leakage_audit(train_idx, test_idx, groups=g_frame)

    X_tr, X_te = profiles[train_idx], profiles[test_idx]
    y_tr, y_te = y_frame[train_idx], y_frame[test_idx]
    g_tr = g_frame[train_idx]

    # ------------- DSGE basis selection on inner-validation split -------
    dsge_grid = select_dsge_basis(
        X_tr, y_tr, g_tr, X_te, y_te, n=dsge_n, ridge=dsge_ridge, seed=seed,
    )
    best_basis = dsge_grid["best"]["basis"]

    # Refit the winning DSGE extractor manually so we can grab the same
    # standardiser + feature matrix for H4 hybrid.
    scaler_dsge = StandardScaler().fit(X_tr)
    X_tr_std = scaler_dsge.transform(X_tr)
    X_te_std = scaler_dsge.transform(X_te)
    extractor = DSGEFeatureExtractor(basis=best_basis, n=dsge_n, ridge=dsge_ridge)
    feat_dsge_tr = extractor.fit_transform(X_tr_std, y_tr)
    feat_dsge_te = extractor.transform(X_te_std)
    # DSGE → LR head (for the H2 head-to-head and for the dsge-only verdict).
    y_pred_dsge = predict_with(feat_dsge_tr, y_tr, feat_dsge_te, "dsge")
    acc_dsge, f1_dsge = _accuracy_macro_f1(y_te, y_pred_dsge)

    # ------------- Fixed-stat baseline (equal feature budget) -----------
    stats_tr = spectral_statistics(X_tr)
    stats_te = spectral_statistics(X_te)
    k_budget = N_CLASSES  # match DSGE feature dim (one log-MSED per class).
    top_idx = topk_anova(stats_tr, y_tr, k=k_budget)
    stat_names = ["flatness", "entropy", "centroid", "skewness", "kurtosis"]
    chosen_stats = [stat_names[i] for i in top_idx]
    feat_stat_tr = stats_tr[:, top_idx]
    feat_stat_te = stats_te[:, top_idx]
    y_pred_stat = predict_with(feat_stat_tr, y_tr, feat_stat_te, "fixed-stat")
    acc_stat, f1_stat = _accuracy_macro_f1(y_te, y_pred_stat)

    # ------------- H2 bootstrap: DSGE vs fixed-stat ---------------------
    h2_bs_f1 = bootstrap_compare(
        y_true=y_te, y_pred_baseline=y_pred_stat, y_pred_hybrid=y_pred_dsge,
        R=bootstrap_R, metric="macro_f1", seed=seed,
    )
    h2_bs_acc = bootstrap_compare(
        y_true=y_te, y_pred_baseline=y_pred_stat, y_pred_hybrid=y_pred_dsge,
        R=bootstrap_R, metric="accuracy", seed=seed + 1,
    )
    h2_pass = bool(h2_bs_f1["significant"] and h2_bs_f1["delta"] > 0)

    # ------------- Position-aware baseline: PCA(20) on standardised log-profile
    scaler_pos = StandardScaler().fit(X_tr)
    pca = PCA(n_components=PCA_DIM_POSITION, random_state=seed)
    feat_pos_tr = pca.fit_transform(scaler_pos.transform(X_tr))
    feat_pos_te = pca.transform(scaler_pos.transform(X_te))
    pca_var_ratio = float(pca.explained_variance_ratio_.sum())
    y_pred_pos = predict_with(feat_pos_tr, y_tr, feat_pos_te, "pos-aware")
    acc_pos, f1_pos = _accuracy_macro_f1(y_te, y_pred_pos)

    # ------------- Hybrid: DSGE-profile (4) + PCA-position (20) ---------
    feat_hyb_tr = np.concatenate([feat_dsge_tr, feat_pos_tr], axis=1)
    feat_hyb_te = np.concatenate([feat_dsge_te, feat_pos_te], axis=1)
    y_pred_hyb = predict_with(feat_hyb_tr, y_tr, feat_hyb_te, "hybrid")
    acc_hyb, f1_hyb = _accuracy_macro_f1(y_te, y_pred_hyb)

    # ------------- H4 bootstrap: hybrid vs position-aware -----------------
    h4_bs_f1 = bootstrap_compare(
        y_true=y_te, y_pred_baseline=y_pred_pos, y_pred_hybrid=y_pred_hyb,
        R=bootstrap_R, metric="macro_f1", seed=seed + 2,
    )
    h4_bs_acc = bootstrap_compare(
        y_true=y_te, y_pred_baseline=y_pred_pos, y_pred_hybrid=y_pred_hyb,
        R=bootstrap_R, metric="accuracy", seed=seed + 3,
    )
    h4_pass = bool(h4_bs_f1["significant"] and h4_bs_f1["delta"] > 0)

    # ------------- Stricter H4*: does DSGE add anything beyond the
    # strongest non-DSGE baseline (fixed-stat + position-aware)? This is
    # the spec-§6 RQ4 question taken seriously: "does the DSGE branch add
    # statistically significant accuracy on top of position-aware features".
    # If the non-DSGE hybrid (fixed-stat + position) already saturates the
    # task, then DSGE adds nothing in practice — which is the bound that
    # spec §7/§8 explicitly says should be reported honestly.
    feat_baseline_tr = np.concatenate([feat_stat_tr, feat_pos_tr], axis=1)
    feat_baseline_te = np.concatenate([feat_stat_te, feat_pos_te], axis=1)
    feat_full_tr = np.concatenate([feat_dsge_tr, feat_stat_tr, feat_pos_tr], axis=1)
    feat_full_te = np.concatenate([feat_dsge_te, feat_stat_te, feat_pos_te], axis=1)
    y_pred_baseline = predict_with(feat_baseline_tr, y_tr, feat_baseline_te, "stat+pos")
    y_pred_full = predict_with(feat_full_tr, y_tr, feat_full_te, "dsge+stat+pos")
    acc_baseline, f1_baseline = _accuracy_macro_f1(y_te, y_pred_baseline)
    acc_full, f1_full = _accuracy_macro_f1(y_te, y_pred_full)
    h4_strict_bs_f1 = bootstrap_compare(
        y_true=y_te, y_pred_baseline=y_pred_baseline, y_pred_hybrid=y_pred_full,
        R=bootstrap_R, metric="macro_f1", seed=seed + 4,
    )
    h4_strict_pass = bool(h4_strict_bs_f1["significant"] and h4_strict_bs_f1["delta"] > 0)

    out = dict(
        seed=seed,
        n_frames_train=int(train_idx.size),
        n_frames_test=int(test_idx.size),
        leakage_audit=audit,
        dsge=dict(
            basis_grid=dsge_grid["comparison"],
            winning_basis=best_basis,
            cond_per_class=dsge_grid["cond_per_class"],
            feature_dim=int(feat_dsge_tr.shape[1]),
            accuracy=acc_dsge, macro_f1=f1_dsge,
        ),
        fixed_stat=dict(
            chosen_stats=chosen_stats,
            feature_dim=int(feat_stat_tr.shape[1]),
            accuracy=acc_stat, macro_f1=f1_stat,
        ),
        position_aware=dict(
            pca_dim=PCA_DIM_POSITION,
            pca_explained_variance_ratio_sum=pca_var_ratio,
            accuracy=acc_pos, macro_f1=f1_pos,
        ),
        hybrid=dict(
            feature_dim=int(feat_hyb_tr.shape[1]),
            accuracy=acc_hyb, macro_f1=f1_hyb,
        ),
        h2=dict(
            macro_f1=h2_bs_f1, accuracy=h2_bs_acc,
            verdict="PASS" if h2_pass else "FAIL",
            passed=h2_pass,
        ),
        h4=dict(
            macro_f1=h4_bs_f1, accuracy=h4_bs_acc,
            verdict="PASS" if h4_pass else "FAIL",
            passed=h4_pass,
        ),
        h4_strict=dict(
            description="Hybrid (DSGE+fixed-stat+pos) vs strong baseline (fixed-stat+pos)",
            baseline_accuracy=acc_baseline, baseline_macro_f1=f1_baseline,
            full_accuracy=acc_full, full_macro_f1=f1_full,
            macro_f1=h4_strict_bs_f1,
            verdict="PASS" if h4_strict_pass else "FAIL",
            passed=h4_strict_pass,
        ),
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "h2_h4.json").write_text(json.dumps(out, indent=2))
        (out_dir / "conditioning.json").write_text(json.dumps(
            dict(winning_basis=best_basis, cond_per_class=dsge_grid["cond_per_class"]),
            indent=2,
        ))

    return out


def _fmt(p: float) -> str:
    return f"{p:.3e}" if p < 1e-4 else f"{p:.4f}"


def print_summary(res: dict) -> None:
    print(f"\n=== H2 / H4 ({res['n_frames_train']} train / {res['n_frames_test']} test frames) ===")
    print("\nDSGE basis grid:")
    print(f"{'basis':<14} {'val_f1':>7} {'test_f1':>8} {'feat':>5} {'max_cond_F':>11}")
    for r in res["dsge"]["basis_grid"]:
        print(f"{r['basis']:<14} {r['val_macro_f1']:>7.4f} {r['test_macro_f1']:>8.4f} "
              f"{r['feature_dim']:>5d} {r['max_cond_F']:>11.2e}")
    print(f"Winning basis (selected on inner-val): {res['dsge']['winning_basis']} "
          f"(cond/class = {res['dsge']['cond_per_class']})")

    print("\nFeature views (LR head, equal n_features=4 for DSGE/fixed-stat):")
    print(f"  DSGE-profile : acc={res['dsge']['accuracy']:.4f} f1={res['dsge']['macro_f1']:.4f}")
    print(f"  Fixed-stat   : acc={res['fixed_stat']['accuracy']:.4f} "
          f"f1={res['fixed_stat']['macro_f1']:.4f}  (chosen: {res['fixed_stat']['chosen_stats']})")
    print(f"  Position-PCA : acc={res['position_aware']['accuracy']:.4f} "
          f"f1={res['position_aware']['macro_f1']:.4f}  "
          f"(PCA({res['position_aware']['pca_dim']}) var={res['position_aware']['pca_explained_variance_ratio_sum']:.3f})")
    print(f"  Hybrid       : acc={res['hybrid']['accuracy']:.4f} f1={res['hybrid']['macro_f1']:.4f}")

    h2 = res["h2"]["macro_f1"]
    print(f"\nH2 (DSGE vs fixed-stat, macro-F1):")
    print(f"  delta = {h2['delta']:+.4f}  p = {_fmt(h2['p_value'])}  "
          f"CI = [{h2['ci_low']:+.4f}, {h2['ci_high']:+.4f}]  → {res['h2']['verdict']}")

    h4 = res["h4"]["macro_f1"]
    print(f"\nH4 (hybrid vs position-aware, macro-F1):")
    print(f"  delta = {h4['delta']:+.4f}  p = {_fmt(h4['p_value'])}  "
          f"CI = [{h4['ci_low']:+.4f}, {h4['ci_high']:+.4f}]  → {res['h4']['verdict']}")

    h4s = res["h4_strict"]["macro_f1"]
    print(f"\nH4* (DSGE+stat+pos vs stat+pos — does DSGE add anything on top "
          f"of the strongest non-DSGE baseline?):")
    print(f"  baseline f1 = {res['h4_strict']['baseline_macro_f1']:.4f}  "
          f"full f1 = {res['h4_strict']['full_macro_f1']:.4f}")
    print(f"  delta = {h4s['delta']:+.4f}  p = {_fmt(h4s['p_value'])}  "
          f"CI = [{h4s['ci_low']:+.4f}, {h4s['ci_high']:+.4f}]  → {res['h4_strict']['verdict']}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = Path(__file__).resolve().parent.parent
        res = run_h2_h4(out_dir=base / "results")
        print_summary(res)
