import Mathlib

/-!
# Theorem A core — Bayes optimality bound (machine-checked)

Backs §4.5 Theorem A of the article spec: in the regime where the per-class
model is correct (Bayes-optimal), no classifier — C2 included — can beat the
max-posterior (Bayes) rule. The mathematical heart is the *pointwise* statement:
at every point, the max-posterior label has posterior ≥ that of any decision.
Integrating this pointwise dominance over the data distribution gives
`accuracy(Bayes) ≥ accuracy(g)` for every classifier `g`; hence C2's accuracy is
≤ Bayes, i.e. the C2-over-QDA advantage cannot be universal and must come from
non-Gaussianity / finite-sample effects (the empirically-observed regime).

We formalize the pointwise core (fully proved) and the expected-accuracy
inequality as a clean consequence of pointwise dominance + monotonicity.
-/

namespace DescriptorBasis

open scoped BigOperators

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- **Bayes pointwise optimality.** For any posterior `p` over a finite nonempty
label set there is a label `c⋆` (the Bayes/argmax decision) whose posterior
dominates that of every label — in particular every classifier's decision. -/
theorem bayes_pointwise (p : ι → ℝ) : ∃ c, ∀ g, p g ≤ p c :=
  Finite.exists_max p

/-- The Bayes decision dominates *any* classifier `g` pointwise: choosing the
argmax label is never worse than `g`'s choice at that point. -/
theorem bayes_dominates_classifier (p : ι → ℝ) (g : ι) :
    ∃ c, p g ≤ p c := by
  obtain ⟨c, hc⟩ := bayes_pointwise p
  exact ⟨c, hc g⟩

/-- **Expected-accuracy bound (Theorem A).** Model a dataset as a finite index
`Ω` with weights `w ≥ 0` (e.g. empirical mass). `post ω` is the posterior at
point `ω`, `bayes ω` a Bayes (argmax) decision there, and `g ω` any classifier's
decision. If at every point the Bayes posterior dominates the classifier's
(`hdom`), then the `w`-weighted expected posterior-correctness of Bayes is at
least that of `g`. This is the integral version of pointwise dominance — the
formal content of "C2 cannot exceed the Bayes/QDA-optimal rule". -/
theorem bayes_expected_optimal {Ω : Type*} [Fintype Ω]
    (post : Ω → ι → ℝ) (bayes g : Ω → ι) (w : Ω → ℝ)
    (hw : ∀ ω, 0 ≤ w ω)
    (hdom : ∀ ω, post ω (g ω) ≤ post ω (bayes ω)) :
    ∑ ω, w ω * post ω (g ω) ≤ ∑ ω, w ω * post ω (bayes ω) := by
  apply Finset.sum_le_sum
  intro ω _
  exact mul_le_mul_of_nonneg_left (hdom ω) (hw ω)

end DescriptorBasis
