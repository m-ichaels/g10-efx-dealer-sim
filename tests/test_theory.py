import numpy as np
import pytest

from g10desk import theory


def random_classes(rng, d=4, n=40, cross=True):
    v = np.zeros((n, d))
    z = rng.choice([1.0, 5.0, 10.0], n)
    for k in range(n):
        i = rng.integers(d)
        side = rng.choice([-1, 1])
        v[k, i] = -side * z[k]
        if cross and k % 3 == 0:
            j = (i + 1 + rng.integers(d - 1)) % d
            v[k, j] = side * z[k]
    alpha, beta = theory.logistic_from_quote(rng.uniform(0.3, 3, n), rng.uniform(0.2, 0.6, n))
    return {"lam": rng.uniform(0.001, 0.05, n), "z": z, "v": v, "alpha": alpha, "beta": beta,
            "mu": rng.uniform(0, 0.5, n)}


def test_lambertw():
    x = np.array([0.0, 1e-9, 0.1, 1.0, np.e, 10.0, 1e6])
    w = theory.lambertw(x)
    assert np.allclose(w * np.exp(w), x, rtol=1e-13, atol=1e-16)
    assert theory.lambertw(np.e) == pytest.approx(1.0, abs=1e-14)


def test_logistic_from_quote_and_optimal_markup_against_grid_search():
    alpha, beta = theory.logistic_from_quote(0.8, 0.3)
    assert theory.optimal_markup(0.0, alpha, beta) == pytest.approx(0.8, rel=1e-12)
    assert theory.hit_prob(0.8, alpha, beta) == pytest.approx(0.3, rel=1e-12)
    for p in (-2.0, -0.5, 0.0, 0.7, 3.0):
        grid = np.linspace(p - 5, p + 20, 2_500_001)
        val = theory.hit_prob(grid, alpha, beta) * (grid - p)
        assert theory.optimal_markup(p, alpha, beta) == pytest.approx(grid[val.argmax()], abs=2e-5)
        assert theory.hamiltonian(p, alpha, beta)[0] == pytest.approx(val.max(), rel=1e-9)


def test_hamiltonian_derivatives():
    alpha, beta = theory.logistic_from_quote(1.5, 0.4)
    for p in (-1.0, 0.0, 0.5, 2.0):
        h = 1e-5
        hp, hm = theory.hamiltonian(p + h, alpha, beta)[0], theory.hamiltonian(p - h, alpha, beta)[0]
        h0, h1, h2 = theory.hamiltonian(p, alpha, beta)
        assert h1 == pytest.approx((hp - hm) / (2 * h), rel=1e-7)
        assert h2 == pytest.approx((hp - 2 * h0 + hm) / h ** 2, rel=1e-4)
        assert -h1 == pytest.approx(theory.hit_prob(theory.optimal_markup(p, alpha, beta), alpha, beta), rel=1e-12)


def test_riccati_solves_the_quadratic_hjb():
    rng = np.random.default_rng(1)
    d = 4
    classes = random_classes(rng, d)
    classes["lam"][::2] *= 1.7          # one-sided flow, so B is not zero
    x = rng.normal(size=(d, d))
    sigma = x @ x.T / d * 0.02 + np.eye(d) * 0.005
    eta = rng.uniform(0.05, 0.5, d)
    gamma = 0.01
    a, b = theory.riccati(classes, sigma, eta, gamma)
    _, _, a2 = theory.hamiltonian(classes["mu"], classes["alpha"], classes["beta"])
    m = np.einsum("k,ki,kj->ij", 2 * a2 * classes["lam"] / classes["z"], classes["v"], classes["v"]) + np.diag(1 / eta)
    assert np.allclose(a @ m @ a, gamma / 2 * sigma, rtol=1e-10, atol=1e-14)
    assert np.all(np.linalg.eigvalsh(a) > 0)
    assert np.abs(b).max() > 0
    r0 = theory.hjb_residual(np.zeros(d), classes, sigma, eta, gamma, a, b)
    for _ in range(5):
        q = rng.normal(scale=20, size=d)
        assert theory.hjb_residual(q, classes, sigma, eta, gamma, a, b) == pytest.approx(r0, rel=1e-9, abs=1e-9)


def test_a_drift_moves_only_the_linear_term():
    """M9b: an expected drift m (bp a second) adds q'm to the stationary HJB; with A unchanged, B - (A M)^-1 m solves
    it, so the residual plus q'm is constant in q (and the unshifted B does not solve it)."""
    rng = np.random.default_rng(3)
    d = 4
    classes = random_classes(rng, d)
    x = rng.normal(size=(d, d))
    sigma = x @ x.T / d * 0.02 + np.eye(d) * 0.005
    eta = rng.uniform(0.05, 0.5, d)
    gamma = 0.01
    a, b, m = theory.riccati(classes, sigma, eta, gamma, return_m=True)
    drift = rng.normal(scale=0.01, size=d)
    b_m = b - np.linalg.solve(a @ m, drift)

    def lhs(q, bb):
        return theory.hjb_residual(q, classes, sigma, eta, gamma, a, bb) + q @ drift
    r0 = lhs(np.zeros(d), b_m)
    for _ in range(5):
        assert lhs(rng.normal(scale=20, size=d), b_m) == pytest.approx(r0, rel=1e-9, abs=1e-9)
    assert abs(lhs(rng.normal(scale=20, size=d), b) - lhs(np.zeros(d), b)) > 1e-6


def test_diagonal_risk_and_usd_pairs_only_reduce_to_one_currency_at_a_time():
    rng = np.random.default_rng(2)
    d = 3
    classes = random_classes(rng, d, cross=False)
    sigma = np.diag([0.02, 0.03, 0.05])
    eta = np.array([0.1, 0.2, 0.4])
    a, _ = theory.riccati(classes, sigma, eta, 0.01)
    assert np.allclose(a, np.diag(np.diag(a)), atol=1e-14)
    _, _, a2 = theory.hamiltonian(classes["mu"], classes["alpha"], classes["beta"])
    for i in range(d):
        m_ii = np.sum(2 * a2 * classes["lam"] * classes["v"][:, i] ** 2 / classes["z"]) + 1 / eta[i]
        assert a[i, i] == pytest.approx(np.sqrt(0.005 * sigma[i, i] / m_ii), rel=1e-12)


def test_hedging_has_a_dead_zone_and_cross_hedges():
    a = np.array([[2.0, 1.2], [1.2, 2.0]]) * 1e-3
    b = np.zeros(2)
    eta, psi = np.array([0.1, 0.1]), np.array([0.05, 0.05])
    assert np.all(theory.hedge_rate(np.array([5.0, 0.0]), a, b, psi, eta) == 0)
    xi = theory.hedge_rate(np.array([100.0, 0.0]), a, b, psi, eta)
    assert xi[0] < 0 and xi[1] < 0            # a long in currency 0 is also sold through the correlated currency 1
