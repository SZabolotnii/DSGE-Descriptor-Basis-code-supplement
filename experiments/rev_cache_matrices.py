"""PRL revision (2026-06-12): build & cache the four headroom descriptor
matrices once, so the revision experiments (lambda sweep, strong baselines,
GAM-knots sensitivity, CWRU n_c sweep, Wilson-Hilferty check) all run off the
same cached (S, y, groups) arrays instead of re-reading raw data.

Caches are exactly the matrices used by the cv_* runs: same builder calls,
same parameters, same seed 2026.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

OUT = _HERE.parent / "results" / "revision_2026-06-12" / "cache"
OUT.mkdir(parents=True, exist_ok=True)


def save(name: str, S, y, g, **meta):
    np.savez_compressed(OUT / f"{name}.npz", S=S, y=y, g=g)
    (OUT / f"{name}.json").write_text(json.dumps(
        dict(name=name, n=int(S.shape[0]), d=int(S.shape[1]),
             n_classes=int(len(np.unique(y))), n_groups=int(len(np.unique(g))),
             **meta), indent=2))
    print(f"[cache] {name}: S{S.shape} classes={len(np.unique(y))} "
          f"groups={len(np.unique(g))}", flush=True)


def main():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        t0 = time.time()
        from run_real import build_real_dataset
        from real_data import discover_recordings
        from h2_equal_budget import spectral_statistics_extended

        for band in ("2G", "5G"):
            print(f">>> RF {band}", flush=True)
            ds = build_real_dataset(n_windows_per_file=200, win_samples=4096,
                                    n_fft=256, hop=128, n_time_blocks=20,
                                    energy_std_thresh=0.8,
                                    max_frames_per_class=5000, seed=2026,
                                    recordings=discover_recordings(band))
            S = spectral_statistics_extended(ds["profiles"])
            save(f"rf_{band.lower()}", S, ds["y"], ds["groups"],
                 class_names=ds["class_names"])
            print(f"    {time.time()-t0:.0f}s elapsed", flush=True)

        print(">>> CWRU 10-class", flush=True)
        from run_cwru import build_cwru_dataset, CLASS_NAMES as CWRU_NAMES
        profiles, y, g, meta = build_cwru_dataset()
        S = spectral_statistics_extended(profiles)
        save("cwru10", S, y, g, class_names=CWRU_NAMES)

        print(">>> UCI HAR", flush=True)
        from run_har import build_har, ACTIVITY_NAMES
        S, y, g = build_har()
        save("har", S, y, g, class_names=ACTIVITY_NAMES)

        print(f"ALL CACHES DONE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
