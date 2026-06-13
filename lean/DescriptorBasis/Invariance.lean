import Mathlib

/-!
# Representation invariance core — Paper 2 (machine-checked target)

Backs `Theory-Paper2-RepresentationInvariance.md`. The load-bearing fact of the
DSGE-profile classifier is that, with the trained per-class parameters fixed, the
mean-squared error of decomposition is a **separable functional of the input
components**:

    MSED_c(x) = (1/d) ∑_k r_c(x_k)

for a single scalar residual `r_c`. Hence it depends on `x` only through the
empirical measure (multiset) of its components, and is therefore invariant under
any permutation of those components (`msed_perm_invariant`). Integer-bin CFO is a
cyclic permutation, so this is exactly the (non-unique) CFO invariance of §4–5;
the convolutional-channel corollary is the *projection* form
(`msedOn_congr_on_support`): a transform that fixes the retained (lifted-in)
components leaves the lifter-restricted MSED unchanged.

What is mechanized here: Theorem 1 (permutation invariance of MSED and of the
per-class feature vector) and Corollary B's exact case. Left to prose (analytic,
mirroring `lean/README.md`'s scoping): the Lipschitz degradation bound
(Proposition 2) and the homomorphic low-quefrency localization of the channel.

NOTE: written for Mathlib `v4.26.0` but **not compiled in this environment** (no
Lean toolchain present); verify with `lake build` before any "machine-checked"
claim, per `lean/README.md`.
-/

namespace Invariance

open scoped BigOperators

variable {ι : Type*} [Fintype ι] {κ : Type*}

/-- Mean-squared error of decomposition as a separable functional: the per-class
residual `r` summed over the components of `x` (Lemma 1). With the trained
parameters fixed, the genuine `MSED_c` has exactly this form with
`r_c(t) = (t - k₀ - ∑ᵢ Kᵢ φᵢ(t))²`. -/
noncomputable def msed (r : ℝ → ℝ) (x : ι → ℝ) : ℝ :=
  (∑ k, r (x k)) / (Fintype.card ι : ℝ)

/-- **Theorem 1 (permutation invariance).** Permuting the components of the input
leaves `msed` unchanged — the feature sees only the multiset of component values. -/
theorem msed_perm_invariant (r : ℝ → ℝ) (x : ι → ℝ) (σ : Equiv.Perm ι) :
    msed r (x ∘ σ) = msed r x := by
  -- the numerator is a sum over components; reindexing by σ leaves it unchanged
  have h : ∑ k, r ((x ∘ σ) k) = ∑ k, r (x k) :=
    Equiv.sum_comp σ (fun k => r (x k))
  unfold msed
  rw [h]

/-- Per-class feature vector: one residual functional per class label. -/
noncomputable def feat (r : κ → ℝ → ℝ) (x : ι → ℝ) : κ → ℝ :=
  fun c => msed (r c) x

/-- The whole feature map (hence any downstream decision) is permutation
invariant — the classification-level statement of Theorem 1. -/
theorem feat_perm_invariant (r : κ → ℝ → ℝ) (x : ι → ℝ) (σ : Equiv.Perm ι) :
    feat r (x ∘ σ) = feat r x := by
  funext c
  simpa [feat] using msed_perm_invariant (r c) x σ

/-- Lifter-restricted MSED: the residual summed over the *retained* index set `S`
only (the high-quefrency band kept after liftering). -/
noncomputable def msedOn (S : Finset ι) (r : ℝ → ℝ) (x : ι → ℝ) : ℝ :=
  ∑ k ∈ S, r (x k)

/-- **Corollary B (exact case).** A transform that leaves every retained component
unchanged — e.g. a convolutional channel confined to the lifted-out (low
quefrency) band, so that on `S` we have `x' = x` — leaves the lifter-restricted
MSED invariant. This is the projection form of the invariance underlying the
FIR-gate positive. -/
theorem msedOn_congr_on_support (S : Finset ι) (r : ℝ → ℝ) (x x' : ι → ℝ)
    (h : ∀ k ∈ S, x' k = x k) : msedOn S r x' = msedOn S r x := by
  unfold msedOn
  exact Finset.sum_congr rfl (fun k hk => by rw [h k hk])

end Invariance
