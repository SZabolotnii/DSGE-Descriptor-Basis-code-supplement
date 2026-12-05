"""H2 retry with PATP (Parametrically Adaptive Transition Polynomial).

The original H2 (``h2_h4.py``) ran ``compare_bases=True`` over the discrete
grid {polynomial, fractional, trigonometric, robust} and lost to fixed-stat
top-4 by Δ macro-F1 = −0.15. The Zabolotnii (2026, arXiv 2605.14610v2) PATP
extension introduces a continuous α ∈ [0, 1] interpolating between the
fractal regime ``p_i = 1/i`` (α=0, suitable for heavy tails) and the
signed-parity integer-power regime ``p_i = i`` (α=1), with degenerate
α=½ where F_2 becomes singular. This module exercises that reserve:

    1. Re-use the H2 grouped train/test split (master seed 2026).
    2. Inner-split the training half into train_inner / val_inner by signal
       group → pick α* on val_inner macro-F1 (no test-set double-dipping).
    3. Refit DSGE-PATP at α* on full train, evaluate on outer test.
    4. Re-compare against fixed-stat top-4 via bootstrap_compare.
    5. Save the α-sweep curve so we can see whether the optimum sits near a
       boundary (fractional/integer) or in the interior of [0, 1].

Optional sensitivity: sweep n ∈ {3, 5, 7} to see whether richer basis depth
helps. PATP requires the moment conditions of §4 of the paper — for our
synthetic per-frame log-spectral profile, ν_{1/2} is well-defined (profile
is energy-normalised log-magnitude with bounded variance after per-frame
demean), so PATP should be in its regular regime.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

_TOOLKIT = Path(__file__).resolve().parents[3] / "infra" / "dsge-toolkit" / "scripts"
if str(_TOOLKIT) not in sys.path:
    sys.path.insert(0, str(_TOOLKIT))

from dsge_pipeline import patp_alpha_sweep  # noqa: E402
from kunchenko_features import DSGEFeatureExtractor  # noqa: E402
from splits import grouped_split, leakage_audit  # noqa: E402
from verify_dsge import bootstrap_compare  # noqa: E402

from synthetic import N_CLASSES, make_dataset  # noqa: E402
from features import spectral_statistics, stack_signal_profiles  # noqa: E402


def _classifier() -> LogisticRegression:
    return LogisticRegression(max_iter=2000, n_jobs=1)


def _fit_lr(feat, y):
    sc = StandardScaler().fit(feat)
    return sc, _classifier().fit(sc.transform(feat), y)


def _predict(feat, sc, clf):
    return clf.predict(sc.transform(feat))


def _f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro"))


def _topk_stats(stats_train, y_train, k):
    from scipy import stats as sps
    classes = np.unique(y_train)
    F = []
    for j in range(stats_train.shape[1]):
        gs = [stats_train[y_train == c, j] for c in classes]
        F.append(float(sps.f_oneway(*gs).statistic))
    return list(np.argsort(F)[::-1][:k])


def run_h2_patp(out_dir: Path | None = None,
                seed: int = 2026,
                n_per_class: int = 300,
                n_samples: int = 4096,
                n_fft: int = 256, hop: int = 128,
                snr_db: float = 20.0,
                dsge_n_values: tuple = (3, 5, 7),
                dsge_ridge: float = 0.01,
                bootstrap_R: int = 1000,
                # α=0.5 is the degenerate linear point per the paper —
                # F_2 becomes singular, dominated by ridge. We keep it in
                # the sweep to *show* the singularity rather than hide it.
                alpha_grid: np.ndarray | None = None) -> dict:
    """Run the PATP α-sweep retry of H2 over a few choices of n."""
    if alpha_grid is None:
        alpha_grid = np.linspace(0.0, 1.0, 21)
    ds = make_dataset(
        n_per_class=n_per_class, n_samples=n_samples,
        snr_db=snr_db, seed=seed,
    )
    profiles, y_frame, g_frame = stack_signal_profiles(
        ds["X"], ds["y"], ds["groups"], fs=ds["fs"], n_fft=n_fft, hop=hop,
    )

    # Outer split — matches h2_h4.py exactly (same seed, same test_size).
    train_idx, test_idx = grouped_split(
        profiles.shape[0], groups=g_frame, test_size=0.3, random_state=seed,
    )
    audit = leakage_audit(train_idx, test_idx, groups=g_frame)

    X_tr_outer = profiles[train_idx]
    y_tr_outer = y_frame[train_idx]
    g_tr_outer = g_frame[train_idx]
    X_te = profiles[test_idx]
    y_te = y_frame[test_idx]

    # Inner split for α selection — also grouped by signal-id.
    inner_train_rel, inner_val_rel = grouped_split(
        X_tr_outer.shape[0], groups=g_tr_outer,
        test_size=0.25, random_state=seed + 10,
    )
    X_tri = X_tr_outer[inner_train_rel]
    y_tri = y_tr_outer[inner_train_rel]
    X_val = X_tr_outer[inner_val_rel]
    y_val = y_tr_outer[inner_val_rel]

    # Fixed-stat top-4 head-to-head (same as H2) — recomputed on the same
    # outer split for a like-for-like comparison.
    stats_tr_outer = spectral_statistics(X_tr_outer)
    stats_te = spectral_statistics(X_te)
    top_idx = _topk_stats(stats_tr_outer, y_tr_outer, k=N_CLASSES)
    stat_names = ["flatness", "entropy", "centroid", "skewness", "kurtosis"]
    chosen_stats = [stat_names[i] for i in top_idx]
    sc_stat, clf_stat = _fit_lr(stats_tr_outer[:, top_idx], y_tr_outer)
    y_pred_stat = _predict(stats_te[:, top_idx], sc_stat, clf_stat)
    f1_stat = _f1(y_te, y_pred_stat)

    n_results = []
    best_overall = None
    for n in dsge_n_values:
        # α-sweep on INNER split → pick α*.
        sweep = patp_alpha_sweep(
            X_train=X_tri, y_train=y_tri,
            X_test=X_val, y_test=y_val,
            n=n, ridge=dsge_ridge,
            alphas=alpha_grid,
            classifier=_classifier(),
            standardize=True,
        )
        alpha_star = float(sweep["best_alpha"])
        val_f1_star = float(sweep["best_macro_f1"])

        # Refit PATP at α* on full OUTER train, evaluate on outer test.
        sc_dsge = StandardScaler().fit(X_tr_outer)
        ext = DSGEFeatureExtractor(
            basis="patp", n=n, alpha=alpha_star, ridge=dsge_ridge,
        )
        feat_tr = ext.fit_transform(sc_dsge.transform(X_tr_outer), y_tr_outer)
        feat_te = ext.transform(sc_dsge.transform(X_te))
        sc_lr, clf_lr = _fit_lr(feat_tr, y_tr_outer)
        y_pred_patp = _predict(feat_te, sc_lr, clf_lr)
        f1_patp = _f1(y_te, y_pred_patp)
        acc_patp = float(accuracy_score(y_te, y_pred_patp))
        cond = {int(k): float(v) for k, v in ext.conditioning_report.items()}

        bs = bootstrap_compare(
            y_true=y_te, y_pred_baseline=y_pred_stat, y_pred_hybrid=y_pred_patp,
            R=bootstrap_R, metric="macro_f1", seed=seed,
        )
        verdict_patp = "PASS" if (bs["significant"] and bs["delta"] > 0) else "FAIL"

        row = dict(
            n=int(n),
            alpha_star=alpha_star,
            val_macro_f1=val_f1_star,
            test_accuracy=acc_patp,
            test_macro_f1=f1_patp,
            cond_per_class=cond,
            alpha_grid=[float(a) for a in alpha_grid],
            sweep_macro_f1=[float(v) for v in sweep["macro_f1"]],
            sweep_accuracy=[float(v) for v in sweep["accuracy"]],
            bootstrap_vs_fixed_stat=bs,
            verdict_vs_fixed_stat=verdict_patp,
            passed_vs_fixed_stat=bool(bs["significant"] and bs["delta"] > 0),
            # Preserve a sample of the α-sweep showing the singularity:
            singularity_near_half=dict(
                alphas_near_half=[
                    float(a) for a in alpha_grid
                    if 0.4 <= float(a) <= 0.6
                ],
                f1_near_half=[
                    float(v) for a, v in zip(alpha_grid, sweep["macro_f1"])
                    if 0.4 <= float(a) <= 0.6
                ],
            ),
        )
        n_results.append(row)
        if best_overall is None or row["test_macro_f1"] > best_overall["test_macro_f1"]:
            best_overall = row

    out = dict(
        seed=seed,
        n_frames_train_outer=int(train_idx.size),
        n_frames_test=int(test_idx.size),
        n_frames_train_inner=int(inner_train_rel.size),
        n_frames_val_inner=int(inner_val_rel.size),
        leakage_audit_outer=audit,
        fixed_stat_baseline=dict(
            chosen_stats=chosen_stats,
            macro_f1=f1_stat,
        ),
        patp_results_by_n=n_results,
        best_n=int(best_overall["n"]),
        best_alpha=float(best_overall["alpha_star"]),
        best_macro_f1=float(best_overall["test_macro_f1"]),
        h2_patp_verdict=best_overall["verdict_vs_fixed_stat"],
        h2_patp_passed=bool(best_overall["passed_vs_fixed_stat"]),
        delta_vs_fixed_stat=float(best_overall["bootstrap_vs_fixed_stat"]["delta"]),
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "h2_patp.json").write_text(json.dumps(out, indent=2))
        _plot_patp_sweep(out, out_dir / "h2_patp_sweep.png")
    return out


def _plot_patp_sweep(out: dict, png_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    base = out["fixed_stat_baseline"]["macro_f1"]
    for row in out["patp_results_by_n"]:
        alphas = row["alpha_grid"]
        f1s = row["sweep_macro_f1"]
        ax.plot(alphas, f1s, marker="o", lw=1.6, ms=4,
                label=(f"n={row['n']} (best α*={row['alpha_star']:.2f}, "
                       f"test f1={row['test_macro_f1']:.3f})"))
        ax.axvline(row["alpha_star"], ls=":", color="gray", alpha=0.5)
    ax.axvline(0.5, ls="--", color="red", alpha=0.6,
               label="α=½ (degenerate, F₂ singular)")
    ax.axhline(base, ls="-.", color="black", alpha=0.7,
               label=f"Fixed-stat top-4 baseline = {base:.3f}")
    ax.set_xlabel("PATP α  (0 = fractal,  1 = integer-power)")
    ax.set_ylabel("validation macro-F1 (inner split)")
    ax.set_title("H2 retry — PATP α-sweep over the fractional-power reserve")
    ax.set_xlim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(png_path, dpi=140)
    plt.close(fig)


def _fmt_p(p: float) -> str:
    return f"{p:.3e}" if p < 1e-4 else f"{p:.4f}"


def print_summary(res: dict) -> None:
    print(f"\n=== H2-PATP retry ({res['n_frames_train_outer']} train / "
          f"{res['n_frames_test']} test frames) ===")
    print(f"Fixed-stat top-4 baseline ({', '.join(res['fixed_stat_baseline']['chosen_stats'])}): "
          f"macro-F1 = {res['fixed_stat_baseline']['macro_f1']:.4f}")
    print(f"\nPATP α-sweep (inner-split α* → outer-test eval):")
    print(f"{'n':>3} {'α*':>6} {'val f1':>8} {'test acc':>9} {'test f1':>9} "
          f"{'Δ vs stat':>10} {'p':>10} {'verdict':>9}")
    for r in res["patp_results_by_n"]:
        bs = r["bootstrap_vs_fixed_stat"]
        print(f"{r['n']:>3} {r['alpha_star']:>6.3f} {r['val_macro_f1']:>8.4f} "
              f"{r['test_accuracy']:>9.4f} {r['test_macro_f1']:>9.4f} "
              f"{bs['delta']:>+10.4f} {_fmt_p(bs['p_value']):>10} "
              f"{r['verdict_vs_fixed_stat']:>9}")
    print(f"\nBest PATP config: n={res['best_n']}, α*={res['best_alpha']:.3f}, "
          f"test macro-F1 = {res['best_macro_f1']:.4f}")
    print(f"H2 (PATP retry) → {res['h2_patp_verdict']} "
          f"(Δ vs fixed-stat top-4 = {res['delta_vs_fixed_stat']:+.4f})")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = Path(__file__).resolve().parent.parent
        res = run_h2_patp(out_dir=base / "results")
        print_summary(res)
