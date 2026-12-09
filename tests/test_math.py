"""
Unit Tests for Mathematical Identities and Core Modules.
Verifies Page's Theorem equality to machine precision, matrix stochasticity,
boundary conditions, finite-population HHI expectation, and AR(1) interpolation limits.
"""

import sys
from pathlib import Path
import numpy as np

# Ensure project root and src are available on path
ROOT_PATH = str(Path(__file__).resolve().parent.parent)
SRC_PATH = str(Path(__file__).resolve().parent.parent / "src")
for p in (ROOT_PATH, SRC_PATH):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.metrics import compute_page_decomposition
from src.networks import generate_watts_strogatz_graph, generate_barabasi_albert_graph, get_degroot_trust_matrix
from src.agents import execute_hybrid_degroot_step


def test_page_diversity_theorem():
    """Verifies (c - theta)^2 == avg_individual_error - cognitive_diversity to 1e-12 tolerance."""
    truth = 100.0
    rng = np.random.default_rng(42)
    estimates = rng.normal(loc=102.0, scale=15.0, size=500)

    results = compute_page_decomposition(estimates, truth)
    residual = results["identity_residual"]

    assert residual < 1e-12, f"Page's Theorem identity violated! Residual: {residual}"
    print(f"✓ Page's Diversity Prediction Theorem verified to residual: {residual:.2e}")


def test_degroot_matrix_stochasticity():
    """Verifies that each row of W sums to exactly 1.0."""
    G = generate_watts_strogatz_graph(n=100, k=4, p=0.1, seed=42)
    W = get_degroot_trust_matrix(G, self_weight=0.5)

    row_sums = np.sum(W, axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-12)
    print("✓ DeGroot trust matrix row-stochasticity verified (all rows sum to 1.0).")


def test_hybrid_degroot_boundary_conditions():
    """Verifies behavior at alpha = 0 (pure social) and alpha = 1 (pure AI)."""
    n = 50
    beliefs = np.ones(n) * 10.0
    ai_advice = np.ones(n) * 50.0
    G = generate_barabasi_albert_graph(n=n, m=2, seed=42)
    W = get_degroot_trust_matrix(G, self_weight=0.5)

    out_social = execute_hybrid_degroot_step(beliefs, W, ai_advice, alpha=0.0)
    np.testing.assert_allclose(out_social, 10.0, atol=1e-12)

    out_ai = execute_hybrid_degroot_step(beliefs, W, ai_advice, alpha=1.0)
    np.testing.assert_allclose(out_ai, 50.0, atol=1e-12)
    print("✓ Hybrid DeGroot boundary conditions (alpha=0.0 and alpha=1.0) verified.")


def test_ar1_covariance_boundary_limits():
    """Verifies analytical AR(1) shared-variance factor matches Dynamic (phi=0) and Static (phi=1) limits."""
    alpha, T = 0.15, 30
    weights = np.array([alpha * ((1.0 - alpha) ** k) for k in range(T)])

    def ar1_var_factor(phi: float) -> float:
        idx = np.arange(T)
        corr_mat = phi ** np.abs(idx[:, None] - idx[None, :])
        return float(weights @ corr_mat @ weights)

    f_dyn = alpha * (1.0 - (1.0 - alpha) ** (2 * T)) / (2.0 - alpha)
    f_stat = (1.0 - (1.0 - alpha) ** T) ** 2

    assert abs(ar1_var_factor(0.0) - f_dyn) < 1e-12
    assert abs(ar1_var_factor(1.0) - f_stat) < 1e-12
    assert f_dyn < ar1_var_factor(0.5) < ar1_var_factor(0.9) < f_stat
    print("✓ AR(1) temporal covariance factor matches dynamic (phi=0) and static (phi=1) boundaries.")


def test_hhi_same_vendor_identity():
    """Verifies exact multinomial E[p_same] == sum_m s_m^2 in finite populations."""
    N = 1000
    shares = np.array([0.60, 0.25, 0.15])
    rng = np.random.default_rng(123)
    p_sames = []
    for _ in range(2000):
        counts = rng.multinomial(N, shares)
        p_sames.append(np.sum(counts * (counts - 1)) / (N * (N - 1)))
    hhi = float(np.sum(shares ** 2))
    assert abs(np.mean(p_sames) - hhi) < 2e-3
    print(f"✓ Finite-population multinomial HHI identity verified: MC={np.mean(p_sames):.4f} vs HHI={hhi:.4f}")


if __name__ == "__main__":
    test_page_diversity_theorem()
    test_degroot_matrix_stochasticity()
    test_hybrid_degroot_boundary_conditions()
    test_ar1_covariance_boundary_limits()
    test_hhi_same_vendor_identity()
    print("\nALL MATHEMATICAL INTEGRITY CHECKS PASSED SUCCESSFULLY.")
