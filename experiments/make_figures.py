"""Regenerate the manuscript figures from the pinned JSON artifacts.

Inputs : results/stats_basis/cv_*.json, table2_pack_stats.json, theory_refine.json
Outputs: figures/fig_cross_domain.pdf, figures/fig_nc_crossover.pdf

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

    methods = ["LR", "QDA", "Ghosh_GAM", "C2", "C1"]
    labels = ["LR", "QDA", "GAM head", "C2", "C1"]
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
    ax.plot(nc, c2, "o-", color="black", label="C2", lw=1.2, ms=4)
    ax.plot(nc, lr, "s--", color="black", mfc="white", label="LR", lw=0.9, ms=4)
    ax.plot(nc[1:], qda[1:], "^:", color="0.4", mfc="white", label="QDA", lw=0.9, ms=4)
    ax.axvline(400, color="0.6", lw=0.7, ls="--")
    ax.annotate("$n_c$-crossover\n(C2 overtakes QDA)", xy=(400, 0.728),
                xytext=(190, 0.60), fontsize=7.5,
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


if __name__ == "__main__":
    fig_cross_domain()
    fig_nc_crossover()
    print(f"Figures written to {OUT}")
