# Stats-as-basis DSGE — does feeding the winning descriptors into the Kunchenko apparatus help?

_Generated 2026-05-20. Seed 2026, bootstrap R=1000, leakage-safe splits,
LR meta-head. Proposal: take the fixed shape descriptors that beat DSGE and use
them as the generating-element basis with optimal per-class weights._

## Two constructions

- **C1 — DSGE over descriptors**: feed the descriptor vector S(x) to the
  toolkit's `DSGEFeatureExtractor` (power/fractional/robust/PATP basis, chosen
  on inner-validation). Reconstruction is component-wise per descriptor.
- **C2 — descriptors literally as basis φ_i, leave-one-out generating element**:
  per class the centred-correlant matrix F_c is the within-class descriptor
  covariance; the summed reconstruction residual equals the per-class
  Mahalanobis quadratic form (x−μ_c)ᵀ F_c⁻¹ (x−μ_c) (Tikhonov-regularised),
  log-transformed and stacked by the DSGE classifier head.

Baselines: **LR(S)** (the fixed-stat winner) and **QDA(S)** (honesty check —
C2 is ≈ QDA in the decision rule, so a real contribution must beat QDA too).

## Results

### RF DroneRF 2G — 11 classes, 11 spectral descriptors (head-room present)

| Method | macro-F1 | vs LR(stats) | verdict |
| --- | ---: | ---: | --- |
| LR(stats) — prior winner | 0.5034 | — | — |
| QDA(stats) | 0.5094 | — | — |
| C1 DSGE-over-stats (robust) | 0.4144 | Δ −0.089, p≈0 | **worse** |
| **C2 Kunchenko-Mahalanobis** | **0.5850** | **Δ +0.082, p≈0, CI[+0.075,+0.089]** | **PASS** |

C2 also beats QDA: Δ +0.076, p≈0, CI [+0.069, +0.083] → **PASS** (C2 ≠ rebranded QDA).

These are the canonical split (rs=2026). **Confirmed over 15 leakage-safe
splits** (see "Repeated-split CV" below): C2 = 0.5615 ± 0.0148 vs LR
0.4803 ± 0.0170, beating LR and QDA on **15/15** splits — the lift is not
split-specific.

### Drilling Volve-vs-FORGE — 2 classes, 33 descriptors (LR≈0.98, control)

| Method | macro-F1 | vs LR(stats) |
| --- | ---: | ---: |
| LR(stats) | 0.9817 | — |
| QDA(stats) | 0.9755 | — |
| C1 DSGE-over-stats (PATP α=0.5) | 0.7653 | Δ −0.216, worse |
| C2 Kunchenko-Mahalanobis | 0.9755 | Δ −0.006, p=0.65 (ns) |

C2 vs QDA: Δ +0.000, p≈1 → identical. No head-room → no lift (expected control).

## Reading

1. **C2 is the first Kunchenko-family method to beat the fixed-stat baseline**
   on equal footing (RF, +0.082, p≈0) — and beats QDA too (+0.076). This
   vindicates the proposal: use the discriminative descriptors as the
   generating-element basis.
2. **The lift comes from per-class JOINT (covariance) structure** — the
   Kunchenko F_c matrix over the descriptor basis. C1 (component-wise power
   basis) ignores cross-descriptor covariance and *loses* (0.41); C2 (full F_c)
   *wins* (0.585). So the gain is the second-order class-conditional structure,
   not nonlinearity per se.
3. **C2 ≠ QDA**: the DSGE head stacks per-class log-reconstruction-errors with a
   learned meta-classifier rather than the fixed QDA argmax rule; that learned
   stacking is what beats plain QDA.
4. **No free lunch on saturated tasks**: on drilling (LR already 0.98) C2 ties
   QDA and matches LR — it neither helps nor hurts where there is no head-room.

## Honest caveats

- This vindicates the **pivot** (discriminative descriptors as basis), **not**
  the original DSGE-Spectral on raw spectra (which lost) nor raw-value DSGE.
- Absolute macro-F1 is modest (2G ≈0.56 over 11 classes; 5G ≈0.71 over 4
  classes) — the *lift* is the result, not state-of-the-art accuracy.
- The lift is **CV-confirmed on two independent bands** (2G +0.081, 5G +0.094 vs
  LR; 15/15 splits each, Wilcoxon p=6.1e-5) — no longer single-split or
  single-band. Remaining external check: a non-DroneRF dataset entirely.
- C2's "Kunchenko" identity is faithful (F_c = within-class centred correlants
  of the descriptor basis; reconstruction-error feature), but its decision-rule
  neighbourhood is regularised QDA + learned stacking — the novelty is the
  representation + the DSGE error-stacking head, and that framing must be stated
  plainly (R2 honesty).

## Bottom line

The proposal works, specifically: **C2 — descriptors as the Kunchenko basis with
per-class covariance F_c and a DSGE error-stacking head — beats both the
fixed-stat baseline and QDA where head-room exists, robustly across 15
leakage-safe splits on two independent bands (2G Δ vs LR +0.081 ± 0.014; 5G
+0.094 ± 0.025; 15/15 each, Wilcoxon p=6.1e-5).** This is
the first positive DSGE-family result in the whole programme, and it reframes the
contribution from "DSGE on raw values/spectra" (which failed across three
datasets) to "Kunchenko per-class second-order modelling in a
discriminative-descriptor space."

## Repeated-split CV confirmation (RF 2G) — `stats_basis_cv.py`

The single-split RF lift was confirmed over **15 independent leakage-safe
grouped splits** (descriptor matrix built once; only the split varies; no
per-split hyperparameter search for C2/LR/QDA).

| method | mean macro-F1 | std |
| --- | ---: | ---: |
| LR(stats) | 0.4803 | 0.0170 |
| QDA(stats) | 0.4844 | 0.0184 |
| **C2 Kunchenko-Mahalanobis** | **0.5615** | 0.0148 |
| C1 DSGE-over-stats (frac, ref) | 0.3550 | 0.0321 |

Paired deltas across splits:

| comparison | mean Δ | std | min Δ | C2 wins | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2 − LR | +0.0812 | 0.0135 | +0.0585 | **15/15** | 6.1e-5 |
| C2 − QDA | +0.0771 | 0.0146 | +0.0489 | **15/15** | 6.1e-5 |

C2 beats LR and QDA on **every** split; the worst-case lift is still +0.059 (vs
LR) and +0.049 (vs QDA). The +0.08 RF lift is therefore **not split-specific** —
it is a robust property of the descriptors-as-Kunchenko-basis construction.
(Wilcoxon p = 6.1e-5 is the n=15 floor — all splits same sign.)

## Independent-band confirmation (RF 5G) — `stats_basis_cv.py 5G`

To check the lift is not tied to the 2G band, the same repeated-split CV was run
on **DroneRF 5G** — a different carrier (5.8 GHz), sample rate (200 MHz) and a
**different set of 4 drone classes** (inspire_2, matrice_210, phantom_4_pro_plus,
typhoon_h). 15 leakage-safe splits, 68 groups.

| method | mean macro-F1 | std |
| --- | ---: | ---: |
| LR(stats) | 0.6109 | 0.0514 |
| QDA(stats) | 0.5834 | 0.0827 |
| **C2 Kunchenko-Mahalanobis** | **0.7053** | 0.0397 |
| C1 DSGE-over-stats (frac, ref) | 0.5609 | 0.0600 |

| comparison | mean Δ | std | min Δ | C2 wins | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2 − LR | +0.0945 | 0.0246 | +0.0603 | **15/15** | 6.1e-5 |
| C2 − QDA | +0.1220 | 0.0560 | +0.0226 | **15/15** | 6.1e-5 |

**Cross-band result:** C2 wins on 15/15 splits on *both* bands — 2G (+0.081 vs LR)
and 5G (+0.094 vs LR) — with an even larger margin on 5G. The advantage is **not
band-specific**. (Higher absolute F1 on 5G simply reflects 4 classes vs 11.)
C1 remains worst on both bands, confirming the gain is the per-class covariance
structure (F_c), not the basis nonlinearity.

## Independent-domain confirmation (CWRU bearing vibration) — `run_cwru.py`

External validation on a **non-DroneRF, non-RF** modality: CWRU 12 kHz
Drive-End bearing vibration (genuine high-rate spectra). Same spectral pipeline
(STFT log-profile → 11 extended descriptors), leakage-safe (file, frame-block)
groups with a 2-frame guard (no raw overlap), 15 repeated splits.

**First attempt — 4-class @0.007" (Normal/IR/Ball/OR): saturated, uninformative.**
LR(stats) = 0.9871 ± 0.0018 (the four fault types separate trivially). C2 ties
(Δ = −0.0013, 4/15). Like drilling (LR 0.98), no head-room → no lift possible.
This is the expected "saturated control" behaviour, not a refutation.

**Informative test — 10-class (fault type × diameter, Normal + IR/Ball/OR ×
{0.007, 0.014, 0.021"}):** the cross-diameter confusions drop LR to ~0.71, so
there is head-room.

| method | mean macro-F1 | std |
| --- | ---: | ---: |
| LR(stats) | 0.7068 | 0.0054 |
| QDA(stats) | 0.7055 | 0.0059 |
| **C2 Kunchenko-Mahalanobis** | **0.7258** | 0.0051 |
| C1 DSGE-over-stats (frac, ref) | 0.2082 | 0.0066 |

| comparison | mean Δ | min Δ | C2 wins | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: |
| C2 − LR | +0.0191 | +0.0126 | **15/15** | 6.1e-5 |
| C2 − QDA | +0.0203 | +0.0156 | **15/15** | 6.1e-5 |

C2 again wins on 15/15 splits on a completely different modality. The lift is
smaller than on RF (+0.019 vs +0.08) but robust and significant; C1 collapses
(0.21) as on every dataset.

## Cross-domain summary — when does C2 (descriptors-as-Kunchenko-basis) help?

| dataset | modality | classes | LR(stats) | C2 | Δ(C2−LR) | C2>LR wins | Δ(C2−QDA) | C2>QDA wins |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| RF DroneRF 2G | RF spectra | 11 | 0.480 | 0.562 | **+0.081** | 15/15 | +0.077 | 15/15 |
| RF DroneRF 5G | RF spectra | 4 | 0.611 | 0.705 | **+0.094** | 15/15 | +0.122 | 15/15 |
| CWRU bearings 10-cls | vibration spectra | 10 | 0.707 | 0.726 | **+0.019** | 15/15 | +0.020 | 15/15 |
| UCI HAR (SKPR_HAR) | inertial shape | 6 | 0.767 | 0.777 | +0.010 | 12/15 | +0.028 | 15/15 |
| Drilling wells | telemetry shape | 2 | 0.982 | ≈0.98 | ~0 (saturated) | n/a | ~0 | n/a |
| CWRU bearings 4-cls | vibration spectra | 4 | 0.987 | ≈0.99 | ~0 (saturated) | n/a | +0.001 | 13/15 |

**Law of the result:**

- **C2 beats QDA essentially always** (15/15 on RF×2, CWRU-10, HAR; 13/15 even on
  saturated CWRU-4) — the per-class covariance F_c + learned error-stacking head
  add value over the textbook QDA rule across every dataset.
- **C2 beats LR wherever the linear baseline has head-room**, but the *margin and
  uniformity scale with how much non-linear/per-class structure LR leaves on the
  table*: decisive on RF (15/15, +0.08–0.09), clear on CWRU-10 (15/15, +0.019),
  modest-and-mixed on HAR (12/15, +0.010); a tie when saturated (drilling,
  CWRU-4).
- **C1 (power-basis-over-descriptors) collapses everywhere** → the gain is the
  per-class covariance structure F_c, not basis nonlinearity.

A robust, cross-modality (RF + vibration + inertial), externally-validated
positive result for the descriptors-as-generating-element-basis construction —
strongest where the task is hard enough to expose per-class second-order
structure, neutral where a linear model already saturates.

## HAR confirmation (UCI HAR / SKPR_HAR) — `run_har.py`

Added the dataset from Zabolotnii's SKPR_HAR work (UCI HAR: 6 activities, 30
subjects, 9 raw inertial channels). Representation S = per-channel time-domain
shape descriptors (9 × 11 = 99). **Subject-held-out** grouping (leakage-safe;
also removes the 50%-overlap window leakage), 15 repeated subject-grouped splits.

| method | mean macro-F1 | std |
| --- | ---: | ---: |
| LR(stats) | 0.7667 | 0.0230 |
| QDA(stats) | 0.7482 | 0.0205 |
| **C2 Kunchenko-Mahalanobis** | **0.7766** | 0.0188 |
| C1 DSGE-over-stats (frac, ref) | 0.2610 | 0.0130 |

| comparison | mean Δ | min Δ | C2 wins | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: |
| C2 − LR | +0.0099 | −0.0171 | 12/15 | 1.8e-2 |
| C2 − QDA | +0.0284 | +0.0116 | **15/15** | 6.1e-5 |

HAR is an **intermediate** case: C2 beats QDA cleanly (15/15) but its edge over
LR is small and *not uniform* (12/15, +0.010) — on 3 subject-splits C2 slightly
trails LR. So the C2-over-LR advantage, decisive on RF, is modest-and-mixed
here. C2-over-QDA (the value of the per-class covariance + stacking head)
remains clean.

**Important distinction from the SKPR_HAR paper.** That work adds DSGE
reconstruction-error features computed on the *raw* signal windows (6-d) on top
of traditional features (hybrid), and reports an accuracy gain. The test here is
a *different* construction — C2/C1 operate on the 99 shape **descriptors**, not
raw windows — so the C1 collapse here neither reproduces nor contradicts the
SKPR_HAR hybrid result; raw-signal DSGE augmentation is a separate, complementary
positive (supported by the dsge-toolkit's hybrid mode).
