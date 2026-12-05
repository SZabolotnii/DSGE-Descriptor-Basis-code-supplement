"""Verification Standard 9 audit — row-level vs cluster bootstrap on real data.

Quantifies how much a row-level (i.i.d.) bootstrap inflates significance on the
grouped datasets used in this project, using the cached descriptor matrices in
`results/revision_2026-06-12/cache/` (each carries real group ids: subject for
HAR, recording/segment for RF, file+condition for CWRU).

For every dataset and every method pair it reports, on the SAME single
leakage-safe split and the SAME predictions:

    * row-level bootstrap  (what `bootstrap_compare` did before this audit)
    * cluster bootstrap    (resampling the dependence unit — Standard 9)

alongside the honest headline — the paired Wilcoxon signed-rank test over
repeated subject/recording-held-out splits — which is READ from the pinned
`results/stats_basis/cv_*.json` rather than recomputed, so the audit cannot
drift from the published tables. (The HAR run was verified to reproduce
`cv_har.json` exactly: mean delta C2-QDA = +0.0284, Wilcoxon p = 6.10e-05.)

Run one dataset at a time (each takes 1-3 min):
    cd DSGE/papers/dsge-spectral
    python3 -W ignore experiments/recompute_resampling_unit.py har
    python3 -W ignore experiments/recompute_resampling_unit.py          # all

Writes/updates `results/resampling_unit_audit.json` and prints a table.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy.stats as sps
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent.parent
CACHE = BASE / "results" / "revision_2026-06-12" / "cache"
TOOLKIT = BASE.parent.parent / "infra" / "dsge-toolkit" / "scripts"
sys.path.insert(0, str(TOOLKIT))
sys.path.insert(0, str(BASE / "experiments"))

from splits import grouped_split  # noqa: E402
from verify_dsge import bootstrap_compare  # noqa: E402
# Reuse the project's own C2 and LR — never reimplement a method that is
# already pinned to published numbers.
from stats_basis import _fit_lr, c2_kunchenko_mahalanobis  # noqa: E402

SEED = 2026
R_BOOT = 1000
TEST_SIZE = 0.3

# cache name -> pinned CV result file holding the repeated-split headline
CV_FILE = {
    "har": "cv_har.json",
    "rf_2g": "cv_rf_2g.json",
    "rf_5g": "cv_rf_5g.json",
    "cwru10": "cv_cwru.json",
}


def _f1(yt, yp):
    return float(f1_score(yt, yp, average="macro", zero_division=0))


def predictions_for_split(S, y, tr, te):
    """Fit the three comparators on one split, return their test predictions."""
    S_tr, y_tr, S_te = S[tr], y[tr], S[te]
    preds = {}

    sc, clf = _fit_lr(S_tr, y_tr)
    preds["LR"] = clf.predict(sc.transform(S_te))

    scq = StandardScaler().fit(S_tr)
    qda = QuadraticDiscriminantAnalysis(reg_param=0.05).fit(
        scq.transform(S_tr), y_tr)
    preds["QDA"] = qda.predict(scq.transform(S_te))

    c2_tr, c2_te = c2_kunchenko_mahalanobis(S_tr, y_tr, S_te)
    sc2, clf2 = _fit_lr(c2_tr, y_tr)
    preds["C2"] = clf2.predict(sc2.transform(c2_te))

    return preds


PAIRS = [("C2", "LR"), ("C2", "QDA")]


def audit_dataset(name: str) -> dict:
    d = np.load(CACHE / f"{name}.npz", allow_pickle=True)
    meta = json.loads((CACHE / f"{name}.json").read_text())
    S, y, g = d["S"], d["y"], d["g"]

    # --- one split: the two bootstraps side by side ------------------------
    tr, te = grouped_split(S.shape[0], groups=g, test_size=TEST_SIZE,
                           random_state=SEED)
    preds = predictions_for_split(S, y, tr, te)
    y_te, g_te = y[te], g[te]
    n_groups_te = int(np.unique(g_te).size)
    rows_per_group = len(y_te) / n_groups_te

    single = {}
    for new, base in PAIRS:
        row = bootstrap_compare(y_te, preds[base], preds[new],
                                R=R_BOOT, seed=SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            clu = bootstrap_compare(y_te, preds[base], preds[new],
                                    R=R_BOOT, seed=SEED, groups=g_te)
        w_row = row["ci_high"] - row["ci_low"]
        w_clu = clu["ci_high"] - clu["ci_low"]
        single[f"{new}_vs_{base}"] = {
            "delta": row["delta"],
            "row_level": {"p_value": row["p_value"],
                          "ci": [row["ci_low"], row["ci_high"]],
                          "ci_width": w_row,
                          "significant": row["significant"]},
            "cluster": {"p_value": clu["p_value"],
                        "ci": [clu["ci_low"], clu["ci_high"]],
                        "ci_width": w_clu,
                        "significant": clu["significant"],
                        "n_groups": clu["n_groups"]},
            "ci_width_ratio_cluster_over_row": (w_clu / w_row) if w_row > 0 else None,
            "verdict_flips": bool(row["significant"] and not clu["significant"]),
        }

    # --- repeated grouped splits: read the pinned headline -----------------
    # Not recomputed on purpose: these are the numbers the manuscript tables
    # are pinned to. Recomputing would risk silent drift; the HAR run was
    # checked once against cv_har.json and matched.
    split_level = {}
    cv_path = BASE / "results" / "stats_basis" / CV_FILE.get(name, "")
    if cv_path.name and cv_path.exists():
        cv = json.loads(cv_path.read_text())
        per_split = cv.get("per_split", [])
        for new, base in PAIRS:
            key = f"delta_{new}_minus_{base}"
            src = cv.get(key)
            if src is None and per_split:
                a = np.array([s[new] for s in per_split], dtype=float)
                b = np.array([s[base] for s in per_split], dtype=float)
                d = a - b
                w = sps.wilcoxon(a, b) if len(set(d.round(12))) > 1 else None
                src = {"mean": float(d.mean()), "std": float(d.std(ddof=1)),
                       "frac_wins": float((d > 0).mean()),
                       "wilcoxon_p": float(w.pvalue) if w else None}
            if src is not None:
                split_level[f"{new}_vs_{base}"] = {
                    "mean_delta": src.get("mean"),
                    # the CV files use either `frac_wins` or `frac_C2_wins`
                    "frac_wins": src.get("frac_wins",
                                         src.get(f"frac_{new}_wins")),
                    "wilcoxon_p": src.get("wilcoxon_p"),
                    "n_splits": cv.get("n_splits"),
                    "source": cv_path.name,
                }

    return {
        "dataset": name,
        "n_rows": int(S.shape[0]),
        "n_groups_total": int(np.unique(g).size),
        "n_classes": int(meta["n_classes"]),
        "single_split": {
            "n_test_rows": int(len(y_te)),
            "n_test_groups": n_groups_te,
            "rows_per_group": round(rows_per_group, 1),
            "sqrt_rows_per_group": round(float(np.sqrt(rows_per_group)), 2),
            "comparisons": single,
        },
        "repeated_grouped_splits": split_level,
    }


def main():
    which = sys.argv[1:] or ["har", "rf_2g", "rf_5g", "cwru10"]
    dest = BASE / "results" / "resampling_unit_audit.json"
    # incremental: keep already-audited datasets so this can be run piecemeal
    out = json.loads(dest.read_text()) if dest.exists() else {}

    for name in which:
        if not (CACHE / f"{name}.npz").exists():
            print(f"[skip] {name}: no cache")
            continue
        print(f"[run] {name} ...", flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[name] = audit_dataset(name)
        dest.write_text(json.dumps(out, indent=2))

    dest.write_text(json.dumps(out, indent=2))

    print("\n=== Verification Standard 9 audit: row-level vs cluster bootstrap ===")
    hdr = (f"{'dataset':8} {'pair':10} {'delta':>8} {'p_row':>9} {'p_clu':>9} "
           f"{'CIw_row':>8} {'CIw_clu':>8} {'x':>5} {'grp':>4} {'flip':>5}")
    print(hdr)
    print("-" * len(hdr))
    for name, o in out.items():
        s = o["single_split"]
        for pair, c in s["comparisons"].items():
            ratio = c["ci_width_ratio_cluster_over_row"]
            print(f"{name:8} {pair:10} {c['delta']:+8.4f} "
                  f"{c['row_level']['p_value']:9.4f} {c['cluster']['p_value']:9.4f} "
                  f"{c['row_level']['ci_width']:8.4f} {c['cluster']['ci_width']:8.4f} "
                  f"{(ratio if ratio else float('nan')):5.1f} "
                  f"{c['cluster']['n_groups']:4d} "
                  f"{'YES' if c['verdict_flips'] else '-':>5}")

    print("\n=== Headline (repeated grouped splits, Wilcoxon signed-rank) ===")

    def _num(x, fmt):
        return format(x, fmt) if isinstance(x, (int, float)) else "n/a"

    for name, o in out.items():
        for pair, v in o["repeated_grouped_splits"].items():
            print(f"{name:8} {pair:10} mean Δ={_num(v['mean_delta'], '+.4f')} "
                  f"wins={_num(v['frac_wins'], '.2f')} "
                  f"Wilcoxon p={_num(v['wilcoxon_p'], '.2e')} "
                  f"(n_splits={v['n_splits']}, from {v.get('source', '?')})")
    print(f"\nSaved: {dest}")


if __name__ == "__main__":
    main()
