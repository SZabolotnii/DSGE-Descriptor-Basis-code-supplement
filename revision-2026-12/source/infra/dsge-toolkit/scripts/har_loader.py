"""UCI HAR Dataset loader + synthetic HAR-mimicking benchmark.

Two paths:

1) `load_uci_har(path)` — point at an extracted UCI HAR Dataset folder
   (downloaded from https://archive.ics.uci.edu/dataset/240) and get
   train/test splits with raw signals (9-channel × 128-sample windows)
   AND the 561 hand-engineered features used in the original paper.

2) `make_synthetic_har(seed=42, ...)` — generate a HAR-mimicking benchmark
   when UCI is unavailable: 6 classes, 9 channels, 128-sample windows,
   per-class activation patterns + Laplace noise. Useful for CI, smoke
   tests, and offline reproducibility checks.

Both return the same dict shape so calling code is interchangeable:
    {
        'X_raw_train': (N, 9*128) flattened,
        'X_raw_test':  (M, 9*128),
        'X_traditional_train': (N, 561) [None for synthetic],
        'X_traditional_test':  (M, 561) [None for synthetic],
        'y_train': (N,),
        'y_test':  (M,),
        'class_names': list of 6 strings,
    }
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


CLASS_NAMES_UCI = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

CHANNEL_NAMES_UCI = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]

WINDOW_LEN = 128
N_CHANNELS = 9
N_CLASSES = 6


def load_uci_har(dataset_path: str) -> dict:
    """Load UCI HAR Dataset from an extracted folder.

    Expected layout (from the official zip):
        dataset_path/
            train/
                X_train.txt              (N x 561 traditional features)
                y_train.txt              (N x 1 labels 1..6)
                Inertial Signals/
                    body_acc_x_train.txt (N x 128) ... 9 files
            test/
                X_test.txt
                y_test.txt
                Inertial Signals/

    Raises clearly if files are missing.
    """
    p = Path(dataset_path)
    if not p.exists():
        raise FileNotFoundError(
            f"UCI HAR Dataset not found at {p}.\n"
            "Download from https://archive.ics.uci.edu/dataset/240/"
            "human+activity+recognition+using+smartphones, extract, and "
            "pass the resulting folder path."
        )

    out = {}
    for split in ("train", "test"):
        split_dir = p / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing split folder: {split_dir}")

        # 561 traditional features
        x_path = split_dir / f"X_{split}.txt"
        y_path = split_dir / f"y_{split}.txt"
        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(f"Missing {x_path} or {y_path}")
        out[f"X_traditional_{split}"] = np.loadtxt(x_path)
        out[f"y_{split}"] = np.loadtxt(y_path, dtype=int) - 1  # 1..6 -> 0..5

        # 9 raw channels
        signals_dir = split_dir / "Inertial Signals"
        if not signals_dir.exists():
            raise FileNotFoundError(
                f"Missing Inertial Signals folder: {signals_dir}"
            )
        channels = []
        for ch in CHANNEL_NAMES_UCI:
            f = signals_dir / f"{ch}_{split}.txt"
            if not f.exists():
                raise FileNotFoundError(f"Missing channel file: {f}")
            channels.append(np.loadtxt(f))      # (N, 128)
        # stack and flatten to (N, 9*128)
        raw = np.stack(channels, axis=1)         # (N, 9, 128)
        out[f"X_raw_{split}"] = raw.reshape(raw.shape[0], -1)

    out["class_names"] = CLASS_NAMES_UCI
    out["source"] = "UCI HAR Dataset"
    return out


def make_synthetic_har(
    seed: int = 42,
    n_per_class_train: int = 300,
    n_per_class_test: int = 100,
    noise_scale: float = 0.4,
) -> dict:
    """Generate a HAR-mimicking benchmark.

    Construction:
      - 6 classes, 9 channels, 128 samples per window (matching UCI HAR).
      - Each class is given a class-specific activation pattern across
        channels and time (e.g. WALKING has periodic peaks on accel x,y;
        LAYING has near-zero gyro and steady gravity on acc z).
      - Noise is Laplace (heavier tails than Gaussian) — this is what
        DSGE/fractional bases are designed to handle.
      - Traditional features are returned as None; the test bench can
        still build a hybrid by using means/stds/percentiles of windows
        if it wants.

    The point of this dataset is *not* to match UCI numbers (an
    impossible task without the same recordings), but to validate that
    the DSGE pipeline produces sensible behaviour on realistically
    structured multi-channel HAR data.
    """
    rng = np.random.default_rng(seed)

    t = np.linspace(0, 4 * np.pi, WINDOW_LEN)  # 4 cycles for periodic classes

    # per-class (channel, time) activation patterns, shape (9, 128)
    patterns = np.zeros((N_CLASSES, N_CHANNELS, WINDOW_LEN))

    # Class 0: WALKING — periodic on acc_x, acc_y; small gyro
    patterns[0, 0] = 0.8 * np.sin(t)
    patterns[0, 1] = 0.6 * np.cos(t)
    patterns[0, 6] = 0.8 * np.sin(t) + 1.0   # total acc x with gravity
    patterns[0, 8] = 0.5                     # gravity on z

    # Class 1: WALKING_UPSTAIRS — bigger accel on z
    patterns[1, 0] = 0.6 * np.sin(t)
    patterns[1, 2] = 1.0 * np.sin(t * 1.5)   # bigger amplitude on z
    patterns[1, 6] = 0.6 * np.sin(t) + 1.0
    patterns[1, 8] = 0.7 * np.sin(t * 1.5)

    # Class 2: WALKING_DOWNSTAIRS — sharper, asymmetric pattern
    patterns[2, 0] = 0.7 * np.sin(t)
    patterns[2, 2] = -1.0 * np.sin(t * 1.5)  # negative direction
    patterns[2, 6] = 0.7 * np.sin(t) + 1.0
    patterns[2, 8] = -0.7 * np.sin(t * 1.5)

    # Class 3: SITTING — near-zero with subtle oscillation
    patterns[3, 6] = 0.05 * np.sin(t * 0.5)
    patterns[3, 7] = 0.05 * np.cos(t * 0.5)
    patterns[3, 8] = 1.0                     # gravity on z (sitting upright)

    # Class 4: STANDING — very similar to SITTING (this is the hard pair)
    patterns[4, 6] = 0.03 * np.sin(t * 0.5)
    patterns[4, 7] = -0.03 * np.cos(t * 0.5)  # tiny opposite phase
    patterns[4, 8] = 0.98                     # slight gravity diff

    # Class 5: LAYING — gravity shifted to x or y (lying on side)
    patterns[5, 6] = 0.95
    patterns[5, 7] = 0.05
    patterns[5, 8] = 0.0

    def _generate_split(n_per_class: int, rng) -> tuple[np.ndarray, np.ndarray]:
        Xs, ys = [], []
        for c in range(N_CLASSES):
            for _ in range(n_per_class):
                # signal = pattern + Laplace noise (heavy tails)
                noise = rng.laplace(0, noise_scale, size=(N_CHANNELS, WINDOW_LEN))
                # plus small sample-specific phase shift for realism
                phase = rng.uniform(-0.3, 0.3)
                shifted = np.roll(patterns[c], int(phase * WINDOW_LEN), axis=-1)
                window = shifted + noise
                Xs.append(window.flatten())
                ys.append(c)
        return np.array(Xs), np.array(ys)

    X_train, y_train = _generate_split(n_per_class_train, rng)
    X_test, y_test = _generate_split(n_per_class_test, rng)

    # Traditional features for synthetic data: mean/std/min/max/p25/p75
    # per channel — gives 54 hand-crafted features, mimicking the role
    # of UCI's 561 features at smaller scale.
    def _traditional_features(X: np.ndarray) -> np.ndarray:
        N = X.shape[0]
        Xr = X.reshape(N, N_CHANNELS, WINDOW_LEN)
        feats = []
        feats.append(Xr.mean(axis=-1))                     # (N, 9)
        feats.append(Xr.std(axis=-1))                      # (N, 9)
        feats.append(Xr.min(axis=-1))                      # (N, 9)
        feats.append(Xr.max(axis=-1))                      # (N, 9)
        feats.append(np.percentile(Xr, 25, axis=-1))       # (N, 9)
        feats.append(np.percentile(Xr, 75, axis=-1))       # (N, 9)
        return np.concatenate(feats, axis=-1)              # (N, 54)

    return {
        "X_raw_train": X_train,
        "X_raw_test": X_test,
        "X_traditional_train": _traditional_features(X_train),
        "X_traditional_test": _traditional_features(X_test),
        "y_train": y_train,
        "y_test": y_test,
        "class_names": ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
                        "SITTING", "STANDING", "LAYING"],
        "source": f"synthetic-har (seed={seed})",
    }
