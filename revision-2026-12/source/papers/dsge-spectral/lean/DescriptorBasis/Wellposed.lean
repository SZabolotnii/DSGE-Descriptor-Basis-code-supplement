import Mathlib

/-!
# Well-posedness of the C2 / Kunchenko per-class model (machine-checked)

Backs §3.2 of the article spec. C2 builds, per class, the Tikhonov-regularized
within-class centred-correlant matrix `F + λ•I` (`F` the empirical covariance of
the descriptor basis, PSD by construction; `λ > 0`). We prove it is positive
definite and hence invertible, so the normal equations `(F+λI)·K = B` have a
unique solution and the Mahalanobis form `(x−μ)ᵀ (F+λI)⁻¹ (x−μ)` is well-defined.
-/

namespace DescriptorBasis

open Matrix

variable {n : Type*} [Fintype n] [DecidableEq n]

omit [Fintype n] in
/-- A positive multiple of the identity is positive definite. -/
theorem smul_one_posDef {lam : ℝ} (hlam : 0 < lam) :
    (lam • (1 : Matrix n n ℝ)).PosDef :=
  (Matrix.PosDef.one).smul hlam

/-- **Well-posedness.** Tikhonov regularization of any PSD correlant matrix is
positive definite. -/
theorem reg_posDef {F : Matrix n n ℝ} (hF : F.PosSemidef)
    {lam : ℝ} (hlam : 0 < lam) :
    (F + lam • (1 : Matrix n n ℝ)).PosDef := by
  have hreg : (lam • (1 : Matrix n n ℝ)).PosDef := smul_one_posDef hlam
  simpa [add_comm] using hreg.add_posSemidef hF

/-- The regularized correlant matrix is invertible — the per-class normal
equations `(F+λI)·K = B` have a unique solution. -/
theorem reg_isUnit {F : Matrix n n ℝ} (hF : F.PosSemidef)
    {lam : ℝ} (hlam : 0 < lam) :
    IsUnit (F + lam • (1 : Matrix n n ℝ)) :=
  (reg_posDef hF hlam).isUnit

end DescriptorBasis
