# Lean 4 formalization — descriptor-basis Kunchenko classifier (C2 = DB-MSED) + representation invariance

> Naming: the code label `C2` is the paper's **DB-MSED** classifier (`C1`=cw, `C0`=argmin).
> See the top-level `README.md` for the full paper↔code map.

Machine-checked lemmas backing the theory of two papers. Paper 1 (C2):
§3.2/§4.5 of `../article1-c2/Spec-Article-Kunchenko-DescriptorBasis.md`. Paper 2 (invariances):
`Theory-Paper2-RepresentationInvariance.md`. Lean 4 `v4.26.0` + Mathlib
(pinned `v4.26.0`). **No `sorry` / `admit` / extra `axiom`.**

## Build

```bash
cd lean
elan override set leanprover/lean4:v4.26.0
lake exe cache get      # reuse prebuilt Mathlib oleans (~/.cache/mathlib)
lake build DescriptorBasis
```

## What is proved

`DescriptorBasis/Wellposed.lean` — well-posedness of the per-class C2 model:
- `smul_one_posDef` — `λ•I` is positive definite for `λ > 0`.
- `reg_posDef` — Tikhonov-regularized correlant `F + λ•I` (PSD `F`, `λ>0`) is
  positive definite.
- `reg_isUnit` — hence invertible: the normal equations `(F+λI)·K = B` have a
  unique solution and the Mahalanobis form `(x−μ)ᵀ(F+λI)⁻¹(x−μ)` is well-defined.

`DescriptorBasis/BayesBound.lean` — core of Theorem A (Bayes optimality bound):
- `bayes_pointwise` — for any posterior over a finite label set there is an
  argmax (Bayes) label dominating all others.
- `bayes_dominates_classifier` — the Bayes label dominates any classifier's
  decision pointwise.
- `bayes_expected_optimal` — under pointwise dominance, the weighted expected
  posterior-correctness of Bayes is ≥ that of any classifier; i.e. C2 cannot
  exceed the Bayes/QDA-optimal rule (the formal content of Theorem A).

`DescriptorBasis/Invariance.lean` — Paper 2 Theorem 1 (representation invariance):
- `msed` — MSED as the separable functional `(1/d) ∑_k r(x_k)` (Lemma 1: with
  trained params fixed, `MSED_c` has exactly this form, so it depends on the
  input only through the empirical measure of its components).
- `msed_perm_invariant` — **Theorem 1**: permuting the input components leaves
  `msed` unchanged (via `Equiv.sum_comp`). Integer-bin CFO is the cyclic-permutation
  instance.
- `feat_perm_invariant` — the per-class feature vector (hence any decision) is
  permutation invariant.
- `msedOn` / `msedOn_congr_on_support` — Corollary B exact case: a transform fixing
  the retained (lifted-in) components leaves the lifter-restricted MSED invariant
  (the convolutional-channel positive).

## Scope (honest)

The heavy analytic step "multivariate-Gaussian Bayes boundary = QDA quadric" is
**not** formalized here; it is the standard density-log-ratio computation and is
left to prose. What is mechanized is the *backbone*: method well-posedness and
the Bayes-risk lower bound on which Theorem A's "C2 ≤ QDA in the Gaussian-optimal
regime" rests.

For Paper 2: the analytic steps are left to prose, mirroring the above —
Proposition 2 (the `O(‖ε‖)` Lipschitz degradation bound that quantifies the H3
near-permutation breakdown) and the homomorphic low-quefrency localization of the
convolutional channel (Corollary B's hypothesis). What is mechanized is the
algebraic backbone: MSED is a measure functional, hence exactly permutation
invariant, and exactly invariant to transforms confined to the lifted-out band.

> `Invariance.lean` was authored where no Lean toolchain was available and is **not
> yet `lake build`-verified**; treat its "machine-checked" status as pending
> compilation (the C2 files were verified previously).

Build artifacts (`.lake/`) and `lake-manifest.json` are git-ignored.
