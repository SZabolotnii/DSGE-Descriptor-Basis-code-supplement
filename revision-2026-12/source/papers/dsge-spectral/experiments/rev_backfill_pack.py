"""A1b backfill (SUBMISSION.md outstanding item): cv_cwru.json / cv_har.json
already store the four pack metrics in their per_split rows (eval_split returns
them), but the top-level summary predates the pack aggregation that the RF
files carry. This rewrites the two JSONs in-place to add, in the exact RF
format (cv_rf_2g.json):

  mean[k], std[k]                         for k in the four pack methods
  delta_C2_minus_pack[k] = {mean,std,min,max,frac_new_wins,wilcoxon_p}

Numbers are recomputed from the stored per_split rows (no re-run, no data read),
then cross-checked against the manuscript-pinned table2_pack_stats.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats as sps

RES = Path(__file__).resolve().parent.parent / "results" / "stats_basis"
PACK = ["C0_fixed_rule", "RDA", "diag_QDA", "Ghosh_GAM"]
PIN_NAME = {"cv_cwru.json": "CWRU 10", "cv_har.json": "UCI HAR"}


def _paired(c2, other):
    d = c2 - other
    w = sps.wilcoxon(c2, other) if len(set(np.round(d, 12))) > 1 else None
    return dict(mean=float(d.mean()), std=float(d.std()), min=float(d.min()),
                max=float(d.max()), frac_new_wins=float((d > 0).mean()),
                wilcoxon_p=float(w.pvalue) if w else None)


def backfill(fname):
    d = json.loads((RES / fname).read_text())
    rows = d["per_split"]
    C2 = np.array([r["C2"] for r in rows])
    cols = {k: np.array([r[k] for r in rows]) for k in PACK}
    for k in PACK:
        d["mean"][k] = float(cols[k].mean())
        d["std"][k] = float(cols[k].std())
    d["delta_C2_minus_pack"] = {k: _paired(C2, cols[k]) for k in PACK}
    (RES / fname).write_text(json.dumps(d, indent=2))

    # cross-check vs the manuscript-pinned table2_pack_stats.json
    pin = json.loads((RES / "table2_pack_stats.json").read_text())[PIN_NAME[fname]]
    print(f"\n=== {fname}  (cross-check vs table2_pack_stats.json) ===")
    print(f"{'method':<14}{'mean(here)':>11}{'mean(pin)':>11}"
          f"{'dC2(here)':>11}{'dC2(pin)':>11}{'wins':>6}{'pin.wins':>9}")
    ok = True
    for k in PACK:
        mh = d["mean"][k]
        mp = pin[k]["mean"]
        dh = d["delta_C2_minus_pack"][k]["mean"]
        dp = pin[k]["delta_C2"]
        wh = int((C2 - cols[k] > 0).sum())
        wp = pin[k]["wins"]
        flag = "" if (abs(mh - mp) < 5e-3 and abs(dh - dp) < 5e-3 and wh == wp) else "  <-- DIFF"
        ok = ok and not flag
        print(f"{k:<14}{mh:>11.4f}{mp:>11.4f}{dh:>+11.4f}{dp:>+11.4f}{wh:>6}{wp:>9}{flag}")
    print("MATCH" if ok else "MISMATCH (investigate)")
    return ok


if __name__ == "__main__":
    all_ok = all(backfill(f) for f in PIN_NAME)
    print("\nALL CONSISTENT" if all_ok else "\nSOME MISMATCH")
