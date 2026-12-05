"""UCI HAR (SKPR_HAR, Zabolotnii) — add Human Activity Recognition to the
cross-domain C2 comparison.

Source: UCI HAR Dataset (the dataset used in github.com/SZabolotnii/SKPR_HAR).
6 activities, 30 subjects, 9 raw inertial channels (body_acc, body_gyro,
total_acc × xyz), 128 samples/window (2.56 s @50 Hz, 50% overlap).

Their work fits per-class DSGE reconstruction models on raw signals and uses the
6-d reconstruction-error vector (+ traditional features) for SVM. Here we slot
HAR into the *same* C2-vs-LR-vs-QDA test used for RF and CWRU:

  - Representation S: per-channel time-domain shape descriptors (the same 11
    used for drilling) → 9 × 11 = 99-dim descriptor vector per window.
  - Leakage-safe grouping: **by subject** (subject-held-out) — a person's
    windows never split across train/test (also removes the 50%-overlap window
    leakage, since overlap is within-subject).
  - Repeated-split CV: 15 subject-grouped splits; C2 (descriptors-as-Kunchenko-
    basis) vs LR(S) vs QDA(S) vs C1 (DSGE power-basis over S).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats as sps

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from run_drilling import shape_descriptors_1ch, STAT_NAMES  # noqa: E402
from stats_basis_cv import eval_split, N_SPLITS, BASE_SEED  # noqa: E402

_HAR = _HERE.parent / "data" / "har" / "UCI HAR Dataset"
CHANNELS = ["body_acc_x", "body_acc_y", "body_acc_z",
            "body_gyro_x", "body_gyro_y", "body_gyro_z",
            "total_acc_x", "total_acc_y", "total_acc_z"]
ACTIVITY_NAMES = ["WALKING", "WALKING_UP", "WALKING_DOWN",
                  "SITTING", "STANDING", "LAYING"]


def _load_split(split: str):
    base = _HAR / split / "Inertial Signals"
    chans = [np.loadtxt(base / f"{c}_{split}.txt") for c in CHANNELS]  # each (n,128)
    X = np.stack(chans, axis=1)  # (n, 9, 128)
    y = np.loadtxt(_HAR / split / f"y_{split}.txt").astype(int) - 1  # 0..5
    subj = np.loadtxt(_HAR / split / f"subject_{split}.txt").astype(int)
    return X, y, subj


def build_har():
    Xtr, ytr, str_ = _load_split("train")
    Xte, yte, ste = _load_split("test")
    X = np.concatenate([Xtr, Xte], axis=0)   # (N, 9, 128)
    y = np.concatenate([ytr, yte])
    subj = np.concatenate([str_, ste])        # group id = subject
    # Per-window per-channel z-score → 11 shape descriptors → 99-d S.
    N = X.shape[0]
    S = np.empty((N, 9 * len(STAT_NAMES)), dtype=np.float64)
    for i in range(N):
        parts = []
        for c in range(9):
            w = X[i, c]
            s = w.std()
            wz = (w - w.mean()) / s if s > 1e-9 else w - w.mean()
            parts.append(shape_descriptors_1ch(wz))
        S[i] = np.concatenate(parts)
    return S, y, subj


def main():
    out_dir = _HERE.parent / "results" / "stats_basis"
    out_dir.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        print(">>> building UCI HAR descriptor matrix", flush=True)
        S, y, g = build_har()
        print(f"S {S.shape}, classes {len(set(y))}, subjects(groups) {len(np.unique(g))}, "
              f"windows {len(y)}", flush=True)

        rows = []
        for i in range(N_SPLITS):
            r = eval_split(S, y, g, rs=BASE_SEED + i)
            rows.append(r)
            print(f"  split {i:2d}: LR={r['LR']:.4f} QDA={r['QDA']:.4f} "
                  f"C2={r['C2']:.4f} C1={r['C1']:.4f}", flush=True)

        def col(k): return np.array([r[k] for r in rows])
        LR, QDA, C2, C1 = col("LR"), col("QDA"), col("C2"), col("C1")
        d_lr, d_qda = C2 - LR, C2 - QDA
        w_lr = sps.wilcoxon(C2, LR).pvalue if len(set(d_lr)) > 1 else None
        w_qda = sps.wilcoxon(C2, QDA).pvalue if len(set(d_qda)) > 1 else None
        summ = dict(
            dataset="UCI HAR (SKPR_HAR) 6-class, subject-held-out",
            n_splits=N_SPLITS, n_classes=6, class_names=ACTIVITY_NAMES,
            n_subjects=int(len(np.unique(g))), n_windows=int(len(y)),
            descriptor="9 channels x 11 shape descriptors = 99",
            mean=dict(LR=float(LR.mean()), QDA=float(QDA.mean()),
                      C2=float(C2.mean()), C1=float(C1.mean())),
            std=dict(LR=float(LR.std()), QDA=float(QDA.std()),
                     C2=float(C2.std()), C1=float(C1.std())),
            delta_C2_minus_LR=dict(mean=float(d_lr.mean()), std=float(d_lr.std()),
                                   min=float(d_lr.min()), frac_wins=float((d_lr > 0).mean()),
                                   wilcoxon_p=float(w_lr) if w_lr else None),
            delta_C2_minus_QDA=dict(mean=float(d_qda.mean()), std=float(d_qda.std()),
                                    min=float(d_qda.min()), frac_wins=float((d_qda > 0).mean()),
                                    wilcoxon_p=float(w_qda) if w_qda else None),
            per_split=rows,
        )
        (out_dir / "cv_har.json").write_text(json.dumps(summ, indent=2))
        print(f"\n=== UCI HAR repeated-split CV ({N_SPLITS} subject-grouped splits, 6 classes) ===")
        for k, v in [("LR", LR), ("QDA", QDA), ("C2", C2), ("C1", C1)]:
            print(f"  {k:<4} {v.mean():.4f} ± {v.std():.4f}")
        print(f"Δ(C2−LR):  mean={d_lr.mean():+.4f} min={d_lr.min():+.4f} "
              f"wins={int((d_lr>0).sum())}/{N_SPLITS} p={(w_lr if w_lr else float('nan')):.2e}")
        print(f"Δ(C2−QDA): mean={d_qda.mean():+.4f} min={d_qda.min():+.4f} "
              f"wins={int((d_qda>0).sum())}/{N_SPLITS} p={(w_qda if w_qda else float('nan')):.2e}")
        print(f"Saved: {out_dir / 'cv_har.json'}")


if __name__ == "__main__":
    main()
