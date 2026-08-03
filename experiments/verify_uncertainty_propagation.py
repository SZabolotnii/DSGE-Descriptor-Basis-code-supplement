"""Numerical check of the measurement-uncertainty propagation (manuscript Sec. 6).

Proposition 6.1 states, for the per-class score D^2_c(x) = u' F_c^{-1} u with
u = u_0 + delta, E[delta] = 0, Cov(delta) = U_s (the first-order GUM descriptor
uncertainty matrix, JCGM 100:2008):

    (5)  E[D^2_c]   = D^2_{c,0} + tr(A U_s)                         (any zero-mean delta)
    (6)  Var[D^2_c] = 4 u_0' A U_s A u_0 + 2 tr((A U_s)^2)          (Gaussian delta)
    (7)  u(log D^2_c) = sqrt(Var[D^2_c]) / (D^2_{c,0} + tr(A U_s))  (first order)

with A = F_c^{-1}. These are algebraic consequences of the metric's definition,
not approximations of it, so this script is a guard against algebra slips rather
than an experiment: (5) and (6) must match Monte Carlo to sampling error, and (7)
is a first-order expansion whose agreement degrades as the relative uncertainty
grows -- which the script also shows, on purpose.

It needs no datasets. If the revision caches are present it additionally reuses a
real F_c estimated from the shipped descriptor matrices, so the identities are
checked on an actual measurement-derived covariance and not only on random ones.

Run:  python experiments/verify_uncertainty_propagation.py
Exit: 0 if every check passes, 1 otherwise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SEED = 2026
N_DRAWS = 4_000_000
LAMBDA = 1e-2          # the manuscript's ridge on standardized descriptors
CACHE = Path(__file__).resolve().parents[1] / "results" / "revision_2026-06-12" / "cache"

fails: list[str] = []


def chk(label: str, claim: float, actual: float, rtol: float) -> None:
    rel = abs(claim - actual) / max(abs(actual), 1e-300)
    ok = rel <= rtol
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: theory={claim:.8g} "
          f"monte-carlo={actual:.8g} rel.err={rel:.2e} (tol {rtol:.0e})")
    if not ok:
        fails.append(label)


def random_psd(rng: np.random.Generator, d: int, scale: float = 1.0) -> np.ndarray:
    """A random positive-definite matrix with a non-trivial correlation pattern."""
    B = rng.normal(size=(d, d))
    return (B @ B.T / d) * scale


def case(name: str, F: np.ndarray, U_s: np.ndarray, rng: np.random.Generator) -> None:
    """Check (5), (6) and (7) on one (F_c, U_s) pair."""
    d = F.shape[0]
    A = np.linalg.inv(F)
    u0 = rng.normal(size=d)

    D2_0 = float(u0 @ A @ u0)
    trAU = float(np.trace(A @ U_s))
    mean_theory = D2_0 + trAU
    var_theory = float(4 * u0 @ A @ U_s @ A @ u0 + 2 * np.trace((A @ U_s) @ (A @ U_s)))
    logvar_theory = var_theory / mean_theory ** 2

    L = np.linalg.cholesky(U_s)
    u = u0 + rng.standard_normal((N_DRAWS, d)) @ L.T
    D2 = np.einsum("ij,jk,ik->i", u, A, u)

    print(f"\n== {name} (d={d}, D^2_0={D2_0:.4f}, tr(A U_s)={trAU:.4f}, "
          f"inflation={trAU / D2_0:.1%}) ==")
    # Monte Carlo standard error on the mean is ~sqrt(var/N); 1e-4 relative is
    # comfortably above it for these magnitudes and well below any real effect.
    chk("(5) E[D^2]", mean_theory, float(D2.mean()), rtol=1e-4)
    chk("(6) Var[D^2]", var_theory, float(D2.var()), rtol=5e-3)
    # (7) is first-order: it is checked against the MC variance of log D^2, and
    # the gap is the second-order term, not an error.
    chk("(7) Var[log D^2] (first order)", logvar_theory, float(np.log(D2).var()), rtol=5e-2)


def main() -> int:
    rng = np.random.default_rng(SEED)
    print(__doc__.splitlines()[0])
    print(f"seed={SEED}, draws={N_DRAWS:,}")

    # --- 1. Synthetic, isotropic uncertainty: the U_s = sigma_m^2 I case that
    #        gives the ridge its "uncertainty floor" reading (Sec. 6).
    d = 11                                    # the manuscript's spectral budget
    F = random_psd(rng, d) + LAMBDA * np.eye(d)
    case("synthetic, isotropic U_s = 0.01 I", F, 0.01 * np.eye(d), rng)

    # --- 2. Synthetic, correlated uncertainty: descriptors computed from one
    #        record share the acquisition chain, so U_s is generally not diagonal.
    F = random_psd(rng, d) + LAMBDA * np.eye(d)
    case("synthetic, correlated U_s", F, random_psd(rng, d, scale=0.02), rng)

    # --- 3. A real F_c, if the revision cache has been built locally.
    cached = sorted(CACHE.glob("*.npz")) if CACHE.is_dir() else []
    if cached:
        z = np.load(cached[0])
        S, y = z["S"], z["y"]                            # cache layout: S, y, g
        c = np.unique(y)[0]
        Sc = (S[y == c] - S.mean(0)) / (S.std(0) + 1e-12)   # manuscript standardization
        F = np.cov(Sc, rowvar=False) + LAMBDA * np.eye(Sc.shape[1])
        case(f"real F_c from {cached[0].name} (class {c})",
             F, 0.01 * np.eye(F.shape[0]), rng)
    else:
        print("\n== real F_c: SKIPPED ==")
        print("  results/revision_2026-06-12/cache is not present (it is not shipped;")
        print("  rebuild it with `python experiments/rev_cache_matrices.py` and the")
        print("  datasets in place). The identities above are matrix identities and")
        print("  do not depend on which positive-definite F_c is used.")

    print()
    if fails:
        print(f"FAILED: {len(fails)} check(s): {', '.join(fails)}")
        return 1
    print("ALL UNCERTAINTY-PROPAGATION IDENTITIES VERIFIED (Sec. 6, Prop. 6.1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
