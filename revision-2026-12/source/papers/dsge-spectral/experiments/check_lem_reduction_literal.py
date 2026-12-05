"""Deterministic check of lem:reduction as literally worded (frozen main_anon.tex:384).

The lemma sets F = F_c = Sigma_c + lambda I (lambda > 0) and calls e_j "the residual of the
within-class best linear predictor of u_j from (u_i)_{i != j}, with residual variance
sigma^2_{c,j}", then asserts e_j = (F^-1 u)_j/(F^-1)_jj and sigma^2_{c,j} = 1/(F^-1)_jj.
Under the within-class law the second-moment matrix of u is Sigma_c, not F. Three readings:
  A. predictor and variance under the within-class law (covariance Sigma)      -- literal
  B. ridge predictor (coefficients from F), variance under the within-class law
  C. predictor and variance under second-moment matrix F (law of u + N(0, lambda I))
"""
import numpy as np

rng = np.random.default_rng(2026)
for d, lam in ((4, 1e-2), (11, 1e-2), (11, 1.0), (30, 0.3)):
    G = rng.normal(size=(d, d + 3))
    Sig = G @ G.T / (d + 3)
    s = np.sqrt(np.diag(Sig)); Sig = Sig / np.outer(s, s)          # unit variances, as after standardization
    F = Sig + lam * np.eye(d)
    Fi, Si = np.linalg.inv(F), np.linalg.inv(Sig)
    u = rng.multivariate_normal(np.zeros(d), Sig)
    eF = (Fi @ u) / np.diag(Fi)                                    # the lemma's e_j
    vF = 1 / np.diag(Fi)                                           # the lemma's sigma^2
    eA, vA, eB, vB = np.empty(d), np.empty(d), np.empty(d), np.empty(d)
    for j in range(d):
        m = np.arange(d) != j
        bA = np.linalg.solve(Sig[np.ix_(m, m)], Sig[m, j])          # BLP under the within-class law
        eA[j] = u[j] - bA @ u[m]
        vA[j] = Sig[j, j] - Sig[j, m] @ bA
        bB = np.linalg.solve(F[np.ix_(m, m)], F[m, j])              # ridge coefficients
        eB[j] = u[j] - bB @ u[m]
        vB[j] = Sig[j, j] - 2 * bB @ Sig[m, j] + bB @ Sig[np.ix_(m, m)] @ bB   # its true residual variance
    D2 = u @ Fi @ u
    print(f"d={d:>2} lambda={lam:<5} | reading A: max|e-eF|={np.max(np.abs(eA-eF)):.3g} "
          f"max rel|var-vF|={np.max(np.abs(vA-vF)/vF):.3g} sum u e/var={np.sum(u*eA/vA):.4f} "
          f"| reading B: max|e-eF|={np.max(np.abs(eB-eF)):.2g} max rel|var-vF|={np.max(np.abs(vB-vF)/vF):.3g} "
          f"sum={np.sum(u*eB/vB):.4f} | reading C (lemma's formulas): sum={np.sum(u*eF/vF):.4f} "
          f"| u'F^-1u={D2:.4f}  u'Sigma^-1u={u@Si@u:.4f}")
