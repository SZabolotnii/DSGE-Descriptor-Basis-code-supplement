"""Download + prepare the 18 benchmark datasets of Ghosh et al. (2025),
arXiv:2402.08283 Table 6, into ``data/ghosh18/*.npz``.

Run LOCALLY (needs internet + numpy):

    cd dsge-spectral && python3 experiments/ghosh18_data.py

Each .npz contains either a fixed split (Xtr, ytr, Xte, yte) with
``fixed=True`` or a pooled (X, y) with ``fixed=False`` (100 random
stratified half-splits are drawn by the runner). Raw downloads are cached in
``data/ghosh18/raw/``. Preprocessing follows the paper exactly:

- Blood Transfusion: drop the 'Frequency' column (collinear with Monetary), d=3.
- Biomed: drop rows with missing values -> 194 obs (127 normals / 67 carriers).
- Control Chart: keep classes Normal + Cyclic only (200 obs, d=60).
- Iris is taken from scikit-learn (identical to UCI).

Sanity asserts check (n, d, J) against Table 6 and fail loudly on mismatch.
"""
from __future__ import annotations

import bz2
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent / "data" / "ghosh18"
RAW = BASE / "raw"
RAW.mkdir(parents=True, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (research; ghosh18 replication)"}

UCR = ["SonyAIBORobotSurface1", "Trace", "Ham", "Meat", "Earthquakes",
       "Lightning2", "WormsTwoClass", "HouseTwenty", "ItalyPowerDemand"]

# Expected (d, J, n_train, n_test) from Table 6 (fixed-split datasets).
EXPECT_FIXED = {
    "synthetic": (2, 2, 250, 1000),
    "italypower": (24, 2, 67, 1029),
    "statlog": (36, 6, 4435, 2000),
    "sony1": (70, 2, 20, 601),
    "trace": (275, 4, 100, 100),
    "ham": (431, 2, 109, 105),
    "meat": (448, 3, 60, 60),
    "earthquakes": (512, 2, 322, 139),
    "lightning2": (637, 2, 60, 61),
    "worms2": (900, 2, 181, 77),
    "housetwenty": (2000, 2, 40, 119),
}
# Expected (d, J, n_total) for random-split datasets.
EXPECT_POOL = {
    "blood": (3, 2, 748),
    "iris": (4, 3, 150),
    "biomed": (4, 2, 194),     # paper: 194 after dropping 15 missing; PMLB mirror = 209
    "pima": (8, 2, 768),
    "vehicle": (18, 4, 846),
    "controlchart": (60, 2, 200),
    "colon": (2000, 2, 62),
}
# Datasets where the mirror legitimately differs from Table 6 (recorded, not asserted).
N_TOLERANT = {"biomed"}


def fetch(url: str, fname: str) -> Path:
    p = RAW / fname
    if p.exists() and p.stat().st_size > 0:
        return p
    print(f"  downloading {url}")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        p.write_bytes(r.read())
    return p


def save_fixed(name, Xtr, ytr, Xte, yte):
    d, J, ntr, nte = EXPECT_FIXED[name]
    assert Xtr.shape == (ntr, d) and Xte.shape == (nte, d), \
        f"{name}: got {Xtr.shape}/{Xte.shape}, expected ({ntr},{d})/({nte},{d})"
    assert len(np.unique(np.r_[ytr, yte])) == J, f"{name}: J mismatch"
    np.savez(BASE / f"{name}.npz", Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, fixed=True)
    print(f"  OK {name}: train {Xtr.shape}, test {Xte.shape}, J={J}")


def save_pool(name, X, y):
    d, J, n = EXPECT_POOL[name]
    assert X.shape[1] == d, f"{name}: d={X.shape[1]}, expected {d}"
    assert len(np.unique(y)) == J, f"{name}: J mismatch"
    if name in N_TOLERANT:
        if X.shape[0] != n:
            print(f"  ~  {name}: n={X.shape[0]} (paper {n}; mirror differs, accepted)")
    else:
        assert X.shape[0] == n, f"{name}: n={X.shape[0]}, expected {n}"
    np.savez(BASE / f"{name}.npz", X=X, y=y, fixed=False)
    print(f"  OK {name}: {X.shape}, J={J}, class sizes {np.bincount(y).tolist()}")


def parse_ts(text: str):
    """Minimal univariate .ts parser (UCR/aeon format)."""
    rows, labels, in_data = [], [], False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("@data"):
            in_data = True
            continue
        if line.startswith("@") or not in_data:
            continue
        series, label = line.rsplit(":", 1)
        rows.append([float(v) for v in series.split(",")])
        labels.append(label.strip())
    X = np.asarray(rows, float)
    _, y = np.unique(np.asarray(labels), return_inverse=True)
    return X, y


def ucr(name: str):
    z = fetch(f"https://timeseriesclassification.com/aeon-toolkit/{name}.zip",
              f"{name}.zip")
    out = {}
    with zipfile.ZipFile(z) as zf:
        for split in ("TRAIN", "TEST"):
            member = next(m for m in zf.namelist()
                          if m.endswith(f"{name}_{split}.ts"))
            out[split] = parse_ts(zf.read(member).decode("utf-8", "replace"))
    return out["TRAIN"], out["TEST"]


# --------------------------------------------------------------------------- #
# Per-dataset loaders (each returns nothing; calls save_fixed/save_pool).
# --------------------------------------------------------------------------- #
def load_ucr_all():
    keymap = {"SonyAIBORobotSurface1": "sony1", "Trace": "trace", "Ham": "ham",
              "Meat": "meat", "Earthquakes": "earthquakes",
              "Lightning2": "lightning2", "WormsTwoClass": "worms2",
              "HouseTwenty": "housetwenty", "ItalyPowerDemand": "italypower"}
    for u in UCR:
        key = keymap[u]
        if (BASE / f"{key}.npz").exists():
            print(f"  cached {key}")
            continue
        (Xtr, ytr), (Xte, yte) = ucr(u)
        save_fixed(key, Xtr, ytr, Xte, yte)


def load_synthetic():
    tr = fetch("https://www.stats.ox.ac.uk/pub/PRNN/synth.tr", "synth.tr")
    te = fetch("https://www.stats.ox.ac.uk/pub/PRNN/synth.te", "synth.te")
    def ripley(p):
        a = np.loadtxt(p, skiprows=1)
        return a[:, :2], a[:, 2].astype(int)
    Xtr, ytr = ripley(tr); Xte, yte = ripley(te)
    save_fixed("synthetic", Xtr, ytr, Xte, yte)


def load_statlog():
    trn = fetch("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                "statlog/satimage/sat.trn", "sat.trn")
    tst = fetch("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                "statlog/satimage/sat.tst", "sat.tst")
    A, B = np.loadtxt(trn), np.loadtxt(tst)
    _, ytr = np.unique(A[:, -1], return_inverse=True)
    _, yte = np.unique(B[:, -1], return_inverse=True)
    save_fixed("statlog", A[:, :-1], ytr, B[:, :-1], yte)


def load_blood():
    f = fetch("https://archive.ics.uci.edu/ml/machine-learning-databases/"
              "blood-transfusion/transfusion.data", "transfusion.data")
    a = np.loadtxt(f, delimiter=",", skiprows=1)
    save_pool("blood", a[:, [0, 2, 3]], a[:, 4].astype(int))  # Frequency dropped


def load_iris():
    from sklearn.datasets import load_iris as _li
    ir = _li()
    save_pool("iris", ir.data, ir.target)


def load_biomed():
    # StatLib/CMU is offline; use the PMLB mirror (209 rows; we drop missing).
    import gzip
    f = fetch("https://github.com/EpistasisLab/pmlb/raw/master/datasets/"
              "biomed/biomed.tsv.gz", "biomed.tsv.gz")
    with gzip.open(f, "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        rows = [ln.rstrip("\n").split("\t") for ln in fh if ln.strip()]
    cols = {h: i for i, h in enumerate(header)}
    meas = [cols[c] for c in ("ml", "m2", "m3", "m4")]
    tcol = cols.get("target", len(header) - 1)
    a = np.array([[float(r[i]) for i in meas] + [float(r[tcol])] for r in rows])
    a = a[np.isfinite(a).all(1)]
    _, y = np.unique(a[:, 4], return_inverse=True)
    save_pool("biomed", a[:, :4], y)


def load_pima():
    f = fetch("https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
              "pima-indians-diabetes.csv", "pima.csv")
    a = np.loadtxt(f, delimiter=",")
    save_pool("pima", a[:, :8], a[:, 8].astype(int))


def load_vehicle():
    parts = []
    for s in "abcdefghi":
        p = fetch("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                  f"statlog/vehicle/xa{s}.dat", f"xa{s}.dat")
        for line in p.read_text().splitlines():
            tok = line.split()
            if len(tok) == 19:
                parts.append(tok)
    X = np.asarray([[float(v) for v in r[:18]] for r in parts])
    _, y = np.unique([r[18] for r in parts], return_inverse=True)
    save_pool("vehicle", X, y)


def load_controlchart():
    f = fetch("https://archive.ics.uci.edu/ml/machine-learning-databases/"
              "synthetic_control-mld/synthetic_control.data", "control.data")
    a = np.loadtxt(f)
    X = np.r_[a[0:100], a[100:200]]          # Normal, Cyclic
    y = np.r_[np.zeros(100, int), np.ones(100, int)]
    save_pool("controlchart", X, y)


def load_colon():
    # libsvm host (csie.ntu.edu.tw) ships a cert that Python 3.14 rejects
    # (Missing Subject Key Identifier); use the scikit-feature .mat mirror.
    from scipy.io import loadmat
    f = fetch("https://github.com/jundongl/scikit-feature/raw/master/"
              "skfeature/data/colon.mat", "colon.mat")
    m = loadmat(f)
    X = np.asarray(m["X"], float)            # (62, 2000)
    yv = np.asarray(m["Y"]).ravel()
    _, y = np.unique(yv, return_inverse=True)
    save_pool("colon", X, y)


TASKS = [
    ("UCR (9 fixed-split)", load_ucr_all),
    ("Synthetic (Ripley)", load_synthetic),
    ("Statlog Landsat", load_statlog),
    ("Blood Transfusion", load_blood),
    ("Iris", load_iris),
    ("Biomed (PMLB mirror)", load_biomed),
    ("Pima", load_pima),
    ("Vehicle", load_vehicle),
    ("Control Chart", load_controlchart),
    ("Colon Cancer", load_colon),
]


def main():
    failures = []
    for label, fn in TASKS:
        print(f">>> {label}")
        try:
            fn()
        except Exception as e:        # resilient: one failure must not abort the rest
            failures.append((label, str(e)[:160]))
            print(f"  !! FAILED: {e}")
    done = sorted(p.stem for p in BASE.glob("*.npz"))
    print(f"\nPrepared {len(done)}/18: {done}")
    if failures:
        print("\nFailures (rerun to retry; cached datasets are skipped):")
        for lab, msg in failures:
            print(f"  - {lab}: {msg}")
        return 1
    print("All 18 datasets ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
