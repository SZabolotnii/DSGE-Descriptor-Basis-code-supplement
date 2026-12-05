"""Post-hoc fairness fix for real-data H2.

The original ``run_real.py`` H2 compares DSGE (feature_dim = n_classes = 11)
against fixed-stat (feature_dim = 5, since only 5 closed-form spectral stats
exist in ``features.spectral_statistics``). That isn't the spec's
"equal feature budget" rule, so we redo H2 at k=5 *on both sides*:

  - DSGE-top-5: take the 11 log-MSED features, keep the top-5 by training
    ANOVA F.
  - Fixed-stat top-5: same as before (all 5 available stats).

If DSGE still wins at the matched k=5 budget, H2's PASS verdict survives a
fair-budget audit. If not, the original PASS was an artefact of the
feature-dim asymmetry.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats as sps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

_TOOLKIT = Path(__file__).resolve().parents[3] / "infra" / "dsge-toolkit" / "scripts"
if str(_TOOLKIT) not in sys.path:
    sys.path.insert(0, str(_TOOLKIT))

from kunchenko_features import DSGEFeatureExtractor  # noqa: E402
from splits import grouped_split  # noqa: E402
from verify_dsge import bootstrap_compare  # noqa: E402

from features import spectral_statistics  # noqa: E402
from real_data import build_real_dataset  # noqa: E402


def _classifier():
    return LogisticRegression(max_iter=2000, n_jobs=1)


def _fit_lr(feat, y):
    sc = StandardScaler().fit(feat)
    return sc, _classifier().fit(sc.transform(feat), y)


def _topk(F_scores, k):
    return list(np.argsort(F_scores)[::-1][:k])


def main(k_budget: int = 5, seed: int = 2026, bootstrap_R: int = 1000):
    base = Path(__file__).resolve().parent.parent
    out = base / "results" / "real" / "h2_budget_fix.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = build_real_dataset(
            n_windows_per_file=200, win_samples=4096,
            n_fft=256, hop=128, n_time_blocks=20,
            energy_std_thresh=0.8, max_frames_per_class=5000,
            seed=seed,
        )
        profiles, y, g = ds["profiles"], ds["y"], ds["groups"]
        train_idx, test_idx = grouped_split(
            profiles.shape[0], groups=g, test_size=0.3, random_state=seed,
        )
        X_tr, X_te = profiles[train_idx], profiles[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        # ----- Fixed-stat top-5 (all 5 stats, since we only have 5) -----
        stats_tr = spectral_statistics(X_tr)
        stats_te = spectral_statistics(X_te)
        # No selection needed when k_budget == 5.
        feat_stat_tr = stats_tr[:, :k_budget]
        feat_stat_te = stats_te[:, :k_budget]
        sc_stat, clf_stat = _fit_lr(feat_stat_tr, y_tr)
        y_pred_stat = clf_stat.predict(sc_stat.transform(feat_stat_te))
        f1_stat = float(f1_score(y_te, y_pred_stat, average="macro"))

        # ----- DSGE winner (read from the corrected h2.json so we stay in
        # sync with whatever the nested-selection pipeline froze) → top-5 by
        # training ANOVA F. -----
        h2_json = base / "results" / "real" / "h2.json"
        winner = json.loads(h2_json.read_text())["winner"]
        if winner["kind"] == "patp":
            ext_kwargs = dict(basis="patp", n=int(winner["n"]),
                              alpha=float(winner["alpha"]), ridge=0.01)
        else:
            ext_kwargs = dict(basis=winner["basis"], n=3, ridge=0.01)
        print(f"Using frozen H2 winner: {winner['kind']} {ext_kwargs}")
        sc_dsge = StandardScaler().fit(X_tr)
        ext = DSGEFeatureExtractor(**ext_kwargs)
        feat_dsge_tr_full = ext.fit_transform(sc_dsge.transform(X_tr), y_tr)
        feat_dsge_te_full = ext.transform(sc_dsge.transform(X_te))
        # Pick top-5 DSGE log-MSEDs by training ANOVA F.
        classes = np.unique(y_tr)
        F_dsge = []
        for j in range(feat_dsge_tr_full.shape[1]):
            gs = [feat_dsge_tr_full[y_tr == c, j] for c in classes]
            F_dsge.append(float(sps.f_oneway(*gs).statistic))
        keep = _topk(F_dsge, k_budget)
        feat_dsge_tr = feat_dsge_tr_full[:, keep]
        feat_dsge_te = feat_dsge_te_full[:, keep]
        sc_lr, clf_lr = _fit_lr(feat_dsge_tr, y_tr)
        y_pred_dsge = clf_lr.predict(sc_lr.transform(feat_dsge_te))
        f1_dsge = float(f1_score(y_te, y_pred_dsge, average="macro"))
        acc_dsge = float(accuracy_score(y_te, y_pred_dsge))
        acc_stat = float(accuracy_score(y_te, y_pred_stat))

        bs = bootstrap_compare(
            y_true=y_te, y_pred_baseline=y_pred_stat, y_pred_hybrid=y_pred_dsge,
            R=bootstrap_R, metric="macro_f1", seed=seed,
        )

        result = dict(
            k_budget=int(k_budget),
            dsge=dict(
                config=ext_kwargs,
                kept_feature_indices=[int(i) for i in keep],
                kept_feature_F_scores=[F_dsge[i] for i in keep],
                test_accuracy=acc_dsge,
                test_macro_f1=f1_dsge,
            ),
            fixed_stat=dict(
                feature_names=["flatness", "entropy", "centroid", "skewness", "kurtosis"],
                test_accuracy=acc_stat,
                test_macro_f1=f1_stat,
            ),
            bootstrap=bs,
            verdict="PASS" if (bs["significant"] and bs["delta"] > 0) else "FAIL",
            note=(
                "Fair-budget H2 retry: frozen H2-winner DSGE top-5 log-MSED "
                "features (selected by training ANOVA F) vs fixed-stat 5 "
                "closed-form features. Winner config read from h2.json."
            ),
        )
        out.write_text(json.dumps(result, indent=2))
        print(f"\n=== H2 fair-budget retry (k={k_budget}) ===")
        print(f"DSGE-PATP top-{k_budget}: acc={acc_dsge:.4f} f1={f1_dsge:.4f}")
        print(f"Fixed-stat   top-{k_budget}: acc={acc_stat:.4f} f1={f1_stat:.4f}")
        print(f"Δ = {bs['delta']:+.4f}  p = {bs['p_value']:.3e}  "
              f"CI = [{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}]")
        print(f"Verdict (fair budget): {result['verdict']}")
        print(f"Saved: {out}")
        return result


if __name__ == "__main__":
    main()
