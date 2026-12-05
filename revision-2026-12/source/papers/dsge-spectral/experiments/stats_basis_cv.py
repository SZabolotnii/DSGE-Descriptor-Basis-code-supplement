"""Repeated-split CV confirmation of the RF C2 lift.

The single-split result had C2 (Kunchenko reconstruction with the descriptor
basis) beating LR(stats) by +0.082 and QDA(stats) by +0.076 on RF DroneRF.
A single leakage-safe split is not enough for a paper claim. Here we build the
RF descriptor matrix once and evaluate over N independent leakage-safe grouped
splits, reporting the distribution of macro-F1 and the *paired* deltas
(C2−LR, C2−QDA) across splits with a Wilcoxon signed-rank test.

Clean repeated-split CV: C2/LR/QDA have no per-split hyperparameter search
(fixed C2 ridge, fixed QDA reg), so the only varying factor is the split. C1
is included as a reference line with a fixed fractional basis (it lost
decisively on the canonical split; not the focus here).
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
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

_TOOLKIT = Path(__file__).resolve().parents[3] / "infra" / "dsge-toolkit" / "scripts"
if str(_TOOLKIT) not in sys.path:
    sys.path.insert(0, str(_TOOLKIT))
from kunchenko_features import DSGEFeatureExtractor  # noqa: E402
from splits import grouped_split  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_real import build_real_dataset  # noqa: E402
from real_data import discover_recordings  # noqa: E402
from h2_equal_budget import spectral_statistics_extended  # noqa: E402
from stats_basis import c2_kunchenko_mahalanobis  # noqa: E402
from baseline_pack import baseline_pack_predict  # noqa: E402  (A1: C0/RDA/diag-QDA/Ghosh-GAM)

N_SPLITS = 15
BASE_SEED = 2026
PACK_KEYS = ["C0_fixed_rule", "RDA", "diag_QDA", "Ghosh_GAM"]


def _lr():
    return LogisticRegression(max_iter=2000, n_jobs=1)


def _fit_lr(X, y):
    sc = StandardScaler().fit(X)
    return sc, _lr().fit(sc.transform(X), y)


def _f1(yt, yp):
    return float(f1_score(yt, yp, average="macro"))


def eval_split(S, y, g, rs):
    tr, te = grouped_split(S.shape[0], groups=g, test_size=0.3, random_state=rs)
    Str, Ste, ytr, yte = S[tr], S[te], y[tr], y[te]
    # LR(stats)
    sc, clf = _fit_lr(Str, ytr); f_lr = _f1(yte, clf.predict(sc.transform(Ste)))
    # QDA(stats)
    scq = StandardScaler().fit(Str)
    qda = QuadraticDiscriminantAnalysis(reg_param=0.05).fit(scq.transform(Str), ytr)
    f_qda = _f1(yte, qda.predict(scq.transform(Ste)))
    # C2 (stats-as-basis Kunchenko = per-class Mahalanobis + DSGE stacking head)
    c2tr, c2te = c2_kunchenko_mahalanobis(Str, ytr, Ste)
    sc2, clf2 = _fit_lr(c2tr, ytr); f_c2 = _f1(yte, clf2.predict(sc2.transform(c2te)))
    # C1 reference (fixed fractional basis over descriptors)
    scd = StandardScaler().fit(Str)
    ext = DSGEFeatureExtractor(basis="fractional", n=3, ridge=0.01)
    d_tr = ext.fit_transform(scd.transform(Str), ytr)
    d_te = ext.transform(scd.transform(Ste))
    sc1, clf1 = _fit_lr(d_tr, ytr); f_c1 = _f1(yte, clf1.predict(sc1.transform(d_te)))
    # A1 baseline-pack (C0/RDA/diag-QDA/Ghosh-GAM) on the same descriptors, equal budget
    pack_yp, _ = baseline_pack_predict(Str, ytr, Ste, seed=rs)
    out = dict(LR=f_lr, QDA=f_qda, C2=f_c2, C1=f_c1)
    out.update({k: _f1(yte, pack_yp[k]) for k in PACK_KEYS})
    return out


def main():
    band = sys.argv[1] if len(sys.argv) > 1 else "2G"
    base = Path(__file__).resolve().parent.parent
    out_dir = base / "results" / "stats_basis"
    out_dir.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        print(f">>> building RF {band} descriptor matrix (once)", flush=True)
        recs = discover_recordings(band)
        ds = build_real_dataset(n_windows_per_file=200, win_samples=4096, n_fft=256,
                                hop=128, n_time_blocks=20, energy_std_thresh=0.8,
                                max_frames_per_class=5000, seed=BASE_SEED,
                                recordings=recs)
        S = spectral_statistics_extended(ds["profiles"])
        y, g = ds["y"], ds["groups"]
        print(f"S {S.shape}, classes {ds['n_classes']}, groups {len(np.unique(g))}", flush=True)

        rows = []
        for i in range(N_SPLITS):
            r = eval_split(S, y, g, rs=BASE_SEED + i)
            rows.append(r)
            print(f"  split {i:2d} (rs={BASE_SEED+i}): "
                  f"LR={r['LR']:.4f} QDA={r['QDA']:.4f} C2={r['C2']:.4f} C1={r['C1']:.4f}",
                  flush=True)

        def col(k): return np.array([r[k] for r in rows])
        LR, QDA, C2, C1 = col("LR"), col("QDA"), col("C2"), col("C1")
        d_c2_lr = C2 - LR
        d_c2_qda = C2 - QDA
        w_lr = sps.wilcoxon(C2, LR) if len(set(d_c2_lr)) > 1 else None
        w_qda = sps.wilcoxon(C2, QDA) if len(set(d_c2_qda)) > 1 else None

        def paired(new, base):
            """Paired Δ(new − base) across splits with Wilcoxon, wins, range."""
            d = new - base
            w = sps.wilcoxon(new, base) if len(set(d)) > 1 else None
            return dict(mean=float(d.mean()), std=float(d.std()),
                        min=float(d.min()), max=float(d.max()),
                        frac_new_wins=float((d > 0).mean()),
                        wilcoxon_p=float(w.pvalue) if w else None)

        pack = {k: col(k) for k in PACK_KEYS}

        summ = dict(
            n_splits=N_SPLITS,
            mean=dict(LR=float(LR.mean()), QDA=float(QDA.mean()),
                      C2=float(C2.mean()), C1=float(C1.mean()),
                      **{k: float(pack[k].mean()) for k in PACK_KEYS}),
            std=dict(LR=float(LR.std()), QDA=float(QDA.std()),
                     C2=float(C2.std()), C1=float(C1.std()),
                     **{k: float(pack[k].std()) for k in PACK_KEYS}),
            delta_C2_minus_LR=dict(mean=float(d_c2_lr.mean()), std=float(d_c2_lr.std()),
                                   min=float(d_c2_lr.min()), max=float(d_c2_lr.max()),
                                   frac_C2_wins=float((d_c2_lr > 0).mean()),
                                   wilcoxon_p=float(w_lr.pvalue) if w_lr else None),
            delta_C2_minus_QDA=dict(mean=float(d_c2_qda.mean()), std=float(d_c2_qda.std()),
                                    min=float(d_c2_qda.min()), max=float(d_c2_qda.max()),
                                    frac_C2_wins=float((d_c2_qda > 0).mean()),
                                    wilcoxon_p=float(w_qda.pvalue) if w_qda else None),
            delta_C2_minus_pack={k: paired(C2, pack[k]) for k in PACK_KEYS},
            per_split=rows,
        )
        summ["band"] = band
        summ["n_classes"] = int(ds["n_classes"])
        summ["class_names"] = ds["class_names"]
        out_name = f"cv_rf_{band.lower()}.json"
        (out_dir / out_name).write_text(json.dumps(summ, indent=2))

        print(f"\n=== RF {band} repeated-split CV ({N_SPLITS} leakage-safe splits, "
              f"{ds['n_classes']} classes) ===")
        print(f"{'method':<12} {'mean':>8} {'std':>7}")
        for k, v in [("LR", LR), ("QDA", QDA), ("C2", C2), ("C1", C1)] + \
                    [(k, pack[k]) for k in PACK_KEYS]:
            print(f"{k:<12} {v.mean():>8.4f} {v.std():>7.4f}")
        print(f"\nΔ(C2−LR):  mean={d_c2_lr.mean():+.4f} std={d_c2_lr.std():.4f} "
              f"min={d_c2_lr.min():+.4f} wins={int((d_c2_lr>0).sum())}/{N_SPLITS} "
              f"Wilcoxon p={(w_lr.pvalue if w_lr else float('nan')):.2e}")
        print(f"Δ(C2−QDA): mean={d_c2_qda.mean():+.4f} std={d_c2_qda.std():.4f} "
              f"min={d_c2_qda.min():+.4f} wins={int((d_c2_qda>0).sum())}/{N_SPLITS} "
              f"Wilcoxon p={(w_qda.pvalue if w_qda else float('nan')):.2e}")
        for k in PACK_KEYS:
            d = C2 - pack[k]
            wk = sps.wilcoxon(C2, pack[k]) if len(set(d)) > 1 else None
            print(f"Δ(C2−{k:<10}): mean={d.mean():+.4f} std={d.std():.4f} "
                  f"min={d.min():+.4f} wins={int((d>0).sum())}/{N_SPLITS} "
                  f"Wilcoxon p={(wk.pvalue if wk else float('nan')):.2e}")
        print(f"Saved: {out_dir / out_name}")


if __name__ == "__main__":
    main()
