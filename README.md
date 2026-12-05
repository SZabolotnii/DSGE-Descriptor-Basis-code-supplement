# DSGE-Descriptor-Basis-code-supplement

Reproduction package for the paper

> **Propagation of Sensor Noise through Descriptor-Based Mahalanobis Scores
> for Measurement Diagnostics**

(earlier title: *Generating-Element Basis Reconstruction as a Second-Order
Feature Metric for Measurement Diagnostics*). Version 1.2.0 adds the December
2026 revision in [`revision-2026-12/`](revision-2026-12/README.md): the
training-only CWRU noise pilot, the nested HAR regularization comparison, the
ZeMA/PTB cylinder uncertainty study, the R7–R13 revision runs and the figure
script, each with its archived output. Everything below describes the code of
versions 1.0–1.1, which the revision keeps unchanged.

Archived release: [10.5281/zenodo.24861669](https://doi.org/10.5281/zenodo.24861669)
(v1.2.0). Concept DOI [10.5281/zenodo.24861668](https://doi.org/10.5281/zenodo.24861668)
always resolves to the latest version.

The object of study (**DB-MSED** in the paper) uses discriminative shape
descriptors as the generating-element basis of Kunchenko's DSGE (decomposition in
a space with a generating element). Per class it forms the Tikhonov-regularized
centred-correlant matrix `F_c`, reduces the per-class reconstruction error
*exactly* to a Mahalanobis quadratic form `D²_c` (Lemma 4.1), and feeds the vector
of `log D²_c` into a multinomial logistic head. Measurement uncertainty is
propagated through that metric in closed form (Sec. 6, Prop. 6.1), which
identifies the ridge `λ` as an uncertainty floor rather than a tuned parameter.
The paper also characterizes the head-capacity ladder (`argmin` ⊂ DB-MSED ⊂ GAM)
under a leakage-safe, equal-budget protocol, with a machine-checked
(Lean 4 + Mathlib) optimality bound and well-posedness result.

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
results/       pinned JSON artifacts the manuscript tables are built from
lean/          Lean 4 development (BayesBound, Wellposed; no `sorry`)
figures/       generated manuscript figures (git-ignored PDFs; make_figures.py)
data/          datasets (not committed — see data/README.md)
```

### Main text

| Script | Produces | Paper artifact |
|---|---|---|
| `experiments/stats_basis.py` | `results/stats_basis/stats_basis.json` | canonical-split RF-2G + drilling control |
| `experiments/stats_basis_cv.py 2G\|5G` | `cv_rf_2g.json`, `cv_rf_5g.json` | Tables 2–3, RF rows |
| `experiments/run_cwru.py` | `cv_cwru.json` | Tables 2–3, CWRU row |
| `experiments/run_har.py` | `cv_har.json` | Tables 2–3, HAR row |
| `experiments/run_drilling.py` | drilling saturated control | Table 2 |
| `experiments/baseline_pack.py` | (library) C0 / RDA / diag-QDA / GAM head | Table 3 |
| `experiments/theory_check.py` | `theory_check.json` | §5.3 non-Gaussianity test |
| `experiments/theory_refine.py` | `theory_refine.json` | §5.3 n_c / d sweeps, Fig. 1 |
| `experiments/make_figures.py` | `figures/*.pdf` | Figs. 1–3 |
| `experiments/ghosh18_data.py` | `data/ghosh18/*.npz` | downloads the 18 Ghosh benchmarks |
| `experiments/run_ghosh18.py` | `results/ghosh18/*` | §8.2 out-of-domain replication, Fig. 3 |
| `experiments/run_ghosh18_descriptor.py` | `results/ghosh18/results_descriptor.json` | §8.2 descriptor pre-stage on the UCR subset |

### Sec. 6 — measurement-uncertainty propagation

| Script | Checks |
|---|---|
| `experiments/verify_uncertainty_propagation.py` | Prop. 6.1 identities (5), (6), (7) by Monte Carlo — no datasets needed |

Sec. 6 is analytical: eqs. (5)–(7) are algebraic consequences of the metric's
definition, so this script is a guard against algebra slips, not an experiment.
It runs on synthetic positive-definite `F_c` out of the box, and additionally on
a real `F_c` estimated from the cached descriptor matrices if the revision cache
has been rebuilt locally. **The manuscript does not report numerical
`u(log D²_c)` values for the four public datasets**: they ship without the
input-covariance and calibration information needed to evaluate `U_s`, which
Sec. 6 and the Limitations state explicitly.

### Appendix D — additional sensitivity analyses

| Script | Produces | Paper artifact |
|---|---|---|
| `experiments/rev_cache_matrices.py` | `results/revision_2026-06-12/cache/*.npz` | cached descriptor matrices (needs the datasets; not shipped, ~15 MB) |
| `experiments/rev_experiments.py` | `results/revision_2026-06-12/R1..R6*.json` | Tables 4–8 and the §8.2 bootstrap CI |
| `experiments/rev_verify.py` | PASS/FAIL report | re-checks every number the manuscript prints against these artifacts |

| Run | JSON | Paper artifact |
|---|---|---|
| R1 λ sweep + Ledoit–Wolf | `R1_lambda_sweep.json` | Table 4 |
| R2 strong general baselines | `R2_strong_baselines.json` | Table 5 |
| R3 GAM-knot robustness | `R3_gam_knots.json` | Table 6 |
| R4 n_c sweep on CWRU-10 | `R4_nc_cwru.json` | Table 7 |
| R5 Wilson–Hilferty stabilization | `R5_wilson_hilferty.json` | Table 8 |
| R6 Ghosh18 bootstrap | `R6_ghosh_bootstrap.json` | §8.2 ρ = 0.61, 95 % CI [0.28, 0.77] |

Table 9 (per-dataset Ghosh18 replication) is built from `results/ghosh18/`.

## Quick start

```bash
pip install -r requirements.txt

# No datasets needed:
python experiments/verify_uncertainty_propagation.py   # Sec. 6 identities
python experiments/rev_verify.py                       # every manuscript number vs artifacts
python experiments/make_figures.py                     # figures from the pinned JSONs

# Full reruns require the datasets (see data/README.md), e.g.:
python experiments/run_cwru.py
python experiments/run_har.py
python experiments/stats_basis_cv.py 2G

# Appendix D, in order (the cache build is the expensive step):
python experiments/rev_cache_matrices.py
python experiments/rev_experiments.py
```

Global seed: `2026`. Splits are leakage-safe (grouped by recording
block/segment/subject); all model selection happens on inner validation
splits; verification follows repeated-split CV + paired Wilcoxon + R=1000
bootstrap (`toolkit/verify_dsge.py`).

## Lean development

`lean/` contains the formal results (Lean 4 + Mathlib, no `sorry`):
`bayes_pointwise`, `bayes_expected_optimal` (Theorem 5.1 core) and
`reg_posDef`, `reg_isUnit` (Proposition 5.2, well-posedness of `F_c + λI`).
`Invariance.lean` belongs to a companion paper and is included because the
package imports it. Build with `lake build` using the pinned `lean-toolchain`.

## Citation

See `CITATION.cff`. Please cite the paper, not only the repository.

## License

MIT — see `LICENSE`.
