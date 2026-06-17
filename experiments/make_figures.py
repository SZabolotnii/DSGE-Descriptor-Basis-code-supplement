"""Regenerate the manuscript figures from the pinned JSON artifacts.

Inputs : results/stats_basis/cv_*.json, table2_pack_stats.json, theory_refine.json,
         results/ghosh18/results.json
Outputs: figures/fig_cross_domain.pdf, fig_nc_crossover.pdf, fig_ghosh18.pdf

Display labels follow the paper: C2 -> DB-MSED, C1 -> cw (data keys stay C2/C1).

Usage:  python experiments/make_figures.py   (from the repository root)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.linewidth": 0.7})

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "stats_basis"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)


def fig_cross_domain():
    cv = {k: json.loads((R / f"cv_{f}.json").read_text()) for k, f in
          [("DroneRF 2G", "rf_2g"), ("DroneRF 5G", "rf_5g"),
           ("CWRU-10", "cwru"), ("UCI HAR", "har")]}
    t2 = json.loads((R / "table2_pack_stats.json").read_text())
    t2map = {"DroneRF 2G": "DroneRF 2G", "DroneRF 5G": "DroneRF 5G",
             "CWRU-10": "CWRU 10", "UCI HAR": "UCI HAR"}

    methods = ["LR", "QDA", "Ghosh_GAM", "C2", "C1"]      # data keys (unchanged)
    labels = ["LR", "QDA", "GAM head", "DB-MSED", "cw"]   # display names (paper)
    hatch = ["", "//", "..", "", "xx"]
    fill = ["white", "white", "white", "0.35", "white"]

    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    x = np.arange(len(cv))
    w = 0.16
    for i, (m, lab) in enumerate(zip(methods, labels)):
        means, stds = [], []
        for ds, d in cv.items():
            if m in d["mean"]:
                means.append(d["mean"][m])
                stds.append(d["std"][m])
            else:
                p = t2[t2map[ds]]["Ghosh_GAM"]
                means.append(p["mean"])
                stds.append(p["std"])
        ax.bar(x + (i - 2) * w, means, w, yerr=stds, capsize=2, label=lab,
               color=fill[i], edgecolor="black", linewidth=0.7, hatch=hatch[i],
               error_kw=dict(lw=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels(list(cv.keys()))
    ax.set_ylabel("Macro-$F_1$")
    ax.set_ylim(0, 1.0)
    ax.legend(ncol=5, fontsize=7.5, frameon=False, loc="upper left",
              columnspacing=1.0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_cross_domain.pdf")


def fig_nc_crossover():
    sw = json.loads((R / "theory_refine.json").read_text())["experiment_B_HAR"]["n_c_sweep"]
    nc = [p["n_c"] for p in sw]
    c2 = [p["c2_f1"] for p in sw]
    lr = [p["lr_f1"] for p in sw]
    qda = [p["qda_f1"] for p in sw]

    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    ax.plot(nc, c2, "o-", color="black", label="DB-MSED", lw=1.2, ms=4)
    ax.plot(nc, lr, "s--", color="black", mfc="white", label="LR", lw=0.9, ms=4)
    ax.plot(nc[1:], qda[1:], "^:", color="0.4", mfc="white", label="QDA", lw=0.9, ms=4)
    ax.axvline(400, color="0.6", lw=0.7, ls="--")
    ax.set_ylim(top=0.845)  # headroom so the crossover label clears the curves
    ax.annotate("$n_c$-crossover\n(DB-MSED $>$ QDA)", xy=(400, 0.728),
                xytext=(300, 0.81), ha="center", fontsize=7.5,
                arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.annotate("QDA undefined on 5/8 splits\nat $n_c=50$ ($n_c<d$, $d=99$)",
                xy=(100, 0.6705), xytext=(57, 0.745), fontsize=7.5,
                arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.set_xscale("log")
    ax.set_xticks(nc)
    ax.set_xticklabels(nc)
    ax.set_xlabel("samples per class $n_c$ (UCI HAR, $d=99$)")
    ax.set_ylabel("Macro-$F_1$")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_nc_crossover.pdf")


def fig_ghosh18():
    """Out-of-domain replication: signed error gap (LMD - DB-MSED) vs sample
    richness log2(n_c/d) across the 18 Ghosh (2025) benchmarks. HDLSS datasets
    (n_c<d, where QDA needs a fallback) are drawn as triangles. Gap and x-axis
    reproduce the manuscript's Spearman rho=0.61, p=0.007."""
    rows = json.loads((ROOT / "results" / "ghosh18" / "results.json").read_text())["rows"]
    xs, gaps, hdlss = [], [], []
    for r in rows.values():
        xs.append(r["log2_nc_d"])
        gaps.append(r["LMD"] - r["C2"])            # positive => DB-MSED better
        hdlss.append(bool(r["qda_fallback"]) or r["nc_min"] < r["d"])
    xs, gaps, hdlss = np.array(xs), np.array(gaps), np.array(hdlss)

    fig, ax = plt.subplots(figsize=(4.8, 2.7))
    ax.axhline(0, color="0.6", lw=0.7, ls="--")
    ax.scatter(xs[~hdlss], gaps[~hdlss], marker="o", s=26, color="black",
               label="$n_c\\geq d$", zorder=3)
    ax.scatter(xs[hdlss], gaps[hdlss], marker="^", s=30, facecolor="white",
               edgecolor="0.35", linewidth=0.9, label="HDLSS ($n_c<d$)", zorder=3)
    ax.set_xlabel("sample richness  $\\log_2(n_c/d)$")
    ax.set_ylabel("error gap  LMD $-$ DB-MSED  (pp)")
    ax.annotate("Spearman $\\rho=0.61$,\n$p=0.007$", xy=(0.04, 0.04),
                xycoords="axes fraction", fontsize=7.5, va="bottom")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_ghosh18.pdf")


if __name__ == "__main__":
    fig_cross_domain()
    fig_nc_crossover()
    fig_ghosh18()
    print(f"Figures written to {OUT}")
