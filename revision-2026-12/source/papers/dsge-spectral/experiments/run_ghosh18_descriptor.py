"""G-BENCH-1b: does the paper's descriptor pre-stage change the Ghosh result?

The descriptor pre-stage summarizes an *ordered signal* by 11 value/dynamics
descriptors. It is meaningful only where the d coordinates form a signal (the
9 UCR time-series datasets), NOT for tabular data (heterogeneous named
attributes: iris/blood/biomed/pima/vehicle/statlog) or gene expression
(colon). We therefore apply it to the UCR subset only.

For each UCR series we compute the paper's 1-channel time-domain descriptors
(skew, kurt, max, min, p05, p95, IQR, roughness, zero-crossing rate, lag-1
autocorr, range) -> d=11, then run C2 on these. Compared against C2 on raw
features (results.json) and the published MD/LMD (Table 7).

Usage:  PYTHONPATH=experiments python3 experiments/run_ghosh18_descriptor.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from run_ghosh18 import PUBLISHED, per_class_d2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "ghosh18"
OUT = BASE / "results" / "ghosh18"

UCR = ["sony1", "trace", "ham", "meat", "earthquakes",
       "lightning2", "worms2", "housetwenty", "italypower"]
LABEL = {"sony1": "SonyAIBO-1", "trace": "Trace", "ham": "Ham", "meat": "Meat",
         "earthquakes": "Earthquakes", "lightning2": "Lightning 2",
         "worms2": "WormsTwoClass", "housetwenty": "HouseTwenty",
         "italypower": "ItalyPowerDemand"}


def shape_descriptors_1ch(w):
    """The paper's 11 distribution/dynamics descriptors for one series."""
    d = w - w.mean()
    var = (d ** 2).mean()
    std = np.sqrt(var) if var > 1e-12 else 1.0
    skew = (d ** 3).mean() / std ** 3
    kurt = (d ** 4).mean() / std ** 4 - 3.0
    p05, p25, p50, p75, p95 = np.percentile(w, [5, 25, 50, 75, 95])
    iqr = p75 - p25
    mad_diff = np.mean(np.abs(np.diff(w)))
    zcr = np.mean(np.abs(np.diff(np.sign(w - p50)))) / 2
    ar1 = np.corrcoef(w[:-1], w[1:])[0, 1] if w.std() > 1e-9 else 0.0
    rng = w.max() - w.min()
    return np.array([skew, kurt, w.max(), w.min(), p05, p95, iqr,
                     mad_diff, zcr, (ar1 if np.isfinite(ar1) else 0.0), rng])


def descriptors(X):
    return np.vstack([shape_descriptors_1ch(row) for row in X])


def c2_error(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    D2tr, D2te, _ = per_class_d2(Ztr, ytr, Zte)
    head = LogisticRegression(max_iter=5000).fit(np.log(D2tr), ytr)
    return float(np.mean(head.predict(np.log(D2te)) != yte) * 100)


def main():
    raw = json.loads((OUT / "results.json").read_text())["rows"]
    rows = {}
    print(f"{'Dataset':18s} {'d':>5s} {'C2-desc':>8s} {'C2-raw':>7s} "
          f"{'MD':>6s} {'LMD':>6s}")
    for name in UCR:
        z = np.load(DATA / f"{name}.npz", allow_pickle=True)
        Xtr, ytr, Xte, yte = z["Xtr"], z["ytr"], z["Xte"], z["yte"]
        Dtr, Dte = descriptors(Xtr), descriptors(Xte)
        err = c2_error(Dtr, ytr, Dte, yte)
        c2raw, md, lmd = raw[name]["C2"], raw[name]["MD"], raw[name]["LMD"]
        rows[name] = {"d_raw": int(Xtr.shape[1]), "C2_desc": err,
                      "C2_raw": c2raw, "MD": md, "LMD": lmd}
        print(f"{LABEL[name]:18s} {Xtr.shape[1]:5d} {err:8.2f} {c2raw:7.2f} "
              f"{md:6.2f} {lmd:6.2f}")

    # summary
    desc = np.array([rows[n]["C2_desc"] for n in UCR])
    rawv = np.array([rows[n]["C2_raw"] for n in UCR])
    lmd = np.array([rows[n]["LMD"] for n in UCR])
    print(f"\nUCR mean error: C2-desc {desc.mean():.1f}  C2-raw {rawv.mean():.1f}  "
          f"LMD {lmd.mean():.1f}")
    print(f"C2-desc beats C2-raw on {int((desc < rawv).sum())}/9; "
          f"beats LMD on {int((desc < lmd - 0.5).sum())}/9")
    (OUT / "results_descriptor.json").write_text(json.dumps(rows, indent=1))
    print(f"Saved {OUT/'results_descriptor.json'}")


if __name__ == "__main__":
    main()
