"""CWRU bearing-fault — independent (non-DroneRF, non-drilling) confirmation of
the C2 stats-as-Kunchenko-basis lift.

CWRU 12 kHz Drive-End, fault-diameter 0.007", all four motor loads (0-3 HP),
four classes by fault type:
  Normal (97-100), Inner Race (105-108), Ball (118-121), Outer Race@6 (130-133).
File→label mapping from the official case.edu 12k-DE table; verified via the
internal `X###_DE_time` variable names and the fault-physics kurtosis signature
(Normal ≈0, IR 2.4, Ball ≈0, OR 4.6).

Genuine 12 kHz vibration → real spectra, so we use the **same spectral pipeline
as RF**: STFT log-magnitude profile per frame (energy-normalised, DC dropped) →
11 extended spectral shape descriptors → repeated-split CV of
C2 (descriptors-as-Kunchenko-basis) vs LR(stats) vs QDA(stats) vs C1.

Leakage-safe grouping: STFT frames (hop 128 < n_fft 256 → adjacent frames share
raw samples) are tiled into blocks of K frames with a guard of
ceil(n_fft/hop)=2 frames dropped between blocks, so no two blocks share raw
samples. group id = (file, block). A grouped split keeps whole blocks together.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy import stats as sps

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
_TOOLKIT = Path(__file__).resolve().parents[3] / "infra" / "dsge-toolkit" / "scripts"
if str(_TOOLKIT) not in sys.path:
    sys.path.insert(0, str(_TOOLKIT))

from features import stft_log_profile  # noqa: E402
from h2_equal_budget import spectral_statistics_extended  # noqa: E402
from stats_basis_cv import eval_split, N_SPLITS, BASE_SEED  # noqa: E402

_CWRU = _HERE.parent / "data" / "cwru"
FS = 12000.0
N_FFT = 256
HOP = 128
K_PER_BLOCK = 12
GUARD_FRAMES = int(np.ceil(N_FFT / HOP))  # frames to drop between blocks → no raw overlap

# file → (class_label, class_id); 10 classes by fault type × diameter, loads 0-3.
# 4-class @0.007" was saturated (LR≈0.99, no head-room); 10-class adds the
# cross-diameter confusions that give a non-trivial baseline.
FILE_MAP = {
    **{n: ("Normal", 0) for n in (97, 98, 99, 100)},
    **{n: ("IR007", 1) for n in (105, 106, 107, 108)},
    **{n: ("IR014", 2) for n in (169, 170, 171, 172)},
    **{n: ("IR021", 3) for n in (209, 210, 211, 212)},
    **{n: ("Ball007", 4) for n in (118, 119, 120, 121)},
    **{n: ("Ball014", 5) for n in (185, 186, 187, 188)},
    **{n: ("Ball021", 6) for n in (222, 223, 224, 225)},
    **{n: ("OR007", 7) for n in (130, 131, 132, 133)},
    **{n: ("OR014", 8) for n in (197, 198, 199, 200)},
    **{n: ("OR021", 9) for n in (234, 235, 236, 237)},
}
CLASS_NAMES = ["Normal", "IR007", "IR014", "IR021", "Ball007", "Ball014",
               "Ball021", "OR007", "OR014", "OR021"]


def _load_de(n: int) -> np.ndarray:
    m = sio.loadmat(str(_CWRU / f"{n}.mat"))
    de = [k for k in m if k.endswith("_DE_time")]
    if not de:
        raise RuntimeError(f"{n}.mat has no *_DE_time variable")
    return m[de[0]].ravel().astype(np.float64)


def build_cwru_dataset():
    """STFT each file → frame profiles; leakage-safe (file, block) groups."""
    profs, ys, gs = [], [], []
    meta = []
    gid = 0
    for fi, (n, (label, cid)) in enumerate(sorted(FILE_MAP.items())):
        sig = _load_de(n)
        prof = stft_log_profile(sig, fs=FS, n_fft=N_FFT, hop=HOP)  # (n_frames, n_bins)
        nf = prof.shape[0]
        # tile frames into blocks of K with a GUARD_FRAMES gap (no raw overlap)
        pos = 0
        kept = 0
        while pos + K_PER_BLOCK <= nf:
            block = prof[pos:pos + K_PER_BLOCK]
            profs.append(block)
            ys.append(np.full(K_PER_BLOCK, cid, dtype=np.int64))
            gs.append(np.full(K_PER_BLOCK, gid, dtype=np.int64))
            kept += K_PER_BLOCK
            gid += 1
            pos += K_PER_BLOCK + GUARD_FRAMES
        meta.append(dict(file=n, label=label, class_id=cid, n_frames=int(nf),
                         kept_frames=int(kept)))
    profiles = np.concatenate(profs, axis=0)
    y = np.concatenate(ys)
    groups = np.concatenate(gs)
    return profiles, y, groups, meta


def main():
    out_dir = _HERE.parent / "results" / "stats_basis"
    out_dir.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        print(">>> building CWRU 12k-DE descriptor matrix", flush=True)
        profiles, y, g, meta = build_cwru_dataset()
        S = spectral_statistics_extended(profiles)
        print(f"profiles {profiles.shape}, S {S.shape}, classes {len(set(y))}, "
              f"groups {len(np.unique(g))}", flush=True)
        for m in meta:
            print(f"  file {m['file']:>3} {m['label']:<11} frames={m['n_frames']:>5} kept={m['kept_frames']}",
                  flush=True)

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
            dataset="CWRU 12k-DE 10-class (type×diameter)", n_splits=N_SPLITS,
            n_classes=len(CLASS_NAMES), class_names=CLASS_NAMES,
            n_groups=int(len(np.unique(g))), n_frames=int(profiles.shape[0]),
            meta=meta,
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
        (out_dir / "cv_cwru.json").write_text(json.dumps(summ, indent=2))
        print(f"\n=== CWRU repeated-split CV ({N_SPLITS} splits, {len(CLASS_NAMES)} classes) ===")
        for k, v in [("LR", LR), ("QDA", QDA), ("C2", C2), ("C1", C1)]:
            print(f"  {k:<4} {v.mean():.4f} ± {v.std():.4f}")
        print(f"Δ(C2−LR):  mean={d_lr.mean():+.4f} min={d_lr.min():+.4f} "
              f"wins={int((d_lr>0).sum())}/{N_SPLITS} p={(w_lr if w_lr else float('nan')):.2e}")
        print(f"Δ(C2−QDA): mean={d_qda.mean():+.4f} min={d_qda.min():+.4f} "
              f"wins={int((d_qda>0).sum())}/{N_SPLITS} p={(w_qda if w_qda else float('nan')):.2e}")
        print(f"Saved: {out_dir / 'cv_cwru.json'}")


if __name__ == "__main__":
    main()
