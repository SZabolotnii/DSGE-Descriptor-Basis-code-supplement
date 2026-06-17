# DSGE-Descriptor-Basis-code-supplement

Reproduction package for the paper

> **Descriptor-Basis Reconstruction in Kunchenko Space: A Cross-Modal
> Second-Order Classifier** — S. V. Zabolotnii, 2026 (preprint).

The method (**DB-MSED** in the paper) uses discriminative shape descriptors as
the generating-element basis of Kunchenko's DSGE (decomposition in a space with
a generating element). Per class it forms the Tikhonov-regularized
centred-correlant matrix `F_c`, reduces the per-class reconstruction error to a
Mahalanobis quadratic form `D²_c`, and feeds the vector of `log D²_c` into a
multinomial logistic head. The paper characterizes the resulting head-capacity
ladder (`argmin` ⊂ DB-MSED ⊂ GAM) under a leakage-safe, equal-budget protocol,
with a machine-checked (Lean 4 + Mathlib) optimality bound and well-posedness
result.

### Naming: paper ↔ code

The paper uses descriptive names; the code and result files (`*.json`) retain
short internal labels for brevity. They map one-to-one:

| Paper name | Code label | What it is |
|---|---|---|
| **DB-MSED** | `C2` | flagship: descriptor-basis log-MSED (per-class log-Mahalanobis + logistic head) |
| **cw** | `C1` | covariance-free / component-wise basis ablation |
| **argmin** | `C0` | fixed-rule nearest-class baseline (`argmin_c D²_c`) |

(`diag-QDA` below is diagonal QDA, a separate baseline — not `cw`.)

## Layout

```
experiments/   experiment drivers and feature extraction (see below)
toolkit/       vendored DSGE toolkit modules (basis, F·K=B solver, splits, bootstrap)
results/       pinned 15-split JSON artifacts the manuscript tables are built from
lean/          Lean 4 development (BayesBound, Wellposed; no `sorry`)
figures/       generated local manuscript figures (git-ignored PDFs; make_figures.py)
data/          datasets (not committed — see data/README.md)
```

Key entry points:

| Script | Produces | Paper artifact |
|---|---|---|
| `experiments/stats_basis.py` | `results/stats_basis/stats_basis.json` | canonical-split RF-2G + drilling control |
| `experiments/stats_basis_cv.py 2G\|5G` | `cv_rf_2g.json`, `cv_rf_5g.json` | Table 1/2 RF rows |
| `experiments/run_cwru.py` | `cv_cwru.json` | Table 1/2 CWRU row |
| `experiments/run_har.py` | `cv_har.json` | Table 1/2 HAR row |
| `experiments/run_drilling.py` | drilling saturated control | Table 1 |
| `experiments/baseline_pack.py` | (library) C0 / RDA / diag-QDA / GAM head | Table 2 |
| `experiments/theory_check.py` | `theory_check.json` | §4.3 non-Gaussianity test |
| `experiments/theory_refine.py` | `theory_refine.json` | §4.3 n_c / d sweeps, Fig. 1 |
| `experiments/make_figures.py` | `figures/*.pdf` | Figs. 1–2 |
| `experiments/ghosh18_data.py` | `data/ghosh18/*.npz` | downloads the 18 Ghosh benchmarks |
| `experiments/run_ghosh18.py` | `results/ghosh18/*` | out-of-domain replication (Fig. 3) |

## Quick start

```bash
pip install -r requirements.txt

# Figures from the pinned JSONs (no datasets needed):
python experiments/make_figures.py

# Full reruns require the datasets (see data/README.md), e.g.:
python experiments/run_cwru.py
python experiments/run_har.py
python experiments/stats_basis_cv.py 2G
```

Global seed: `2026`. Splits are leakage-safe (grouped by recording
block/segment/subject); all model selection happens on inner validation
splits; verification follows repeated-split CV + paired Wilcoxon + R=1000
bootstrap (`toolkit/verify_dsge.py`).

## Lean development

`lean/` contains the formal results (Lean 4 + Mathlib, no `sorry`):
`bayes_pointwise`, `bayes_expected_optimal` (Theorem A core) and
`reg_posDef`, `reg_isUnit` (Proposition: well-posedness of `F_c + λI`).
`Invariance.lean` belongs to a companion paper and is included because the
package imports it. Build with `lake build` using the pinned `lean-toolchain`.

## Citation

See `CITATION.cff`. Please cite the paper, not only the repository.

## License

MIT — see `LICENSE`.
