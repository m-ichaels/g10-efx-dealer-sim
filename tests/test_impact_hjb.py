"""F6: arXiv:2601.13421's HJB solved by policy iteration (g10desk/impact_hjb.py)."""
import numpy as np

from g10desk import impact_hjb as ih, theory
from test_theory import random_classes


def test_lambertw_of_an_exponential_matches_theory_and_extends_past_overflow():
    y = np.linspace(-30.0, 20.0, 101)
    assert np.allclose(ih.lambertw_exp(y), theory.lambertw(np.exp(y)), rtol=1e-13, atol=1e-300)
    big = np.array([25.0, 100.0, 800.0, 5000.0])
    w = ih.lambertw_exp(big)
    assert np.allclose(w + np.log(w), big, rtol=1e-15)
    h, dh = ih.hamiltonian(np.array([-500.0, 0.0, 3.0]), 0.5, 2.0)
    h0, dh0, _ = theory.hamiltonian(np.array([0.0, 3.0]), 0.5, 2.0)
    assert np.allclose(h[1:], h0) and np.allclose(dh[1:], dh0)
    assert abs(dh[0] + 1.0) < 2e-3                                      # far below: the quote is almost always hit


def _one_currency(seed=0, psi=0.0):
    """Random request classes on one currency, each mirrored on the other side (so B = 0)."""
    rng = np.random.default_rng(seed)
    half = random_classes(rng, d=1, n=12, cross=False)
    classes = {key: np.concatenate([half[key], -half[key] if key == "v" else half[key]]) for key in half}
    classes["mu"] = np.zeros(classes["lam"].size)
    sigma, eta = np.array([[0.05]]), np.array([0.05])
    p_grid = np.linspace(-ih.P_MAX, ih.P_MAX, ih.NP)
    changes, h, dh = ih.tables(classes, 0, np.zeros(classes["lam"].size), p_grid)
    return classes, sigma, eta, p_grid, changes, h, dh


def test_without_spread_or_impact_the_solution_is_the_closed_form_near_zero_inventory():
    """psi = 0, k = 0: the execution Hamiltonian is quadratic and near zero inventory the quote Hamiltonians are close
    to their second-order expansion, so the value's slope is the closed form's -(2 A q + B) (B = 0 here), up to the
    expansion's higher orders and the grid (1 M)."""
    classes, sigma, eta, p_grid, changes, h, dh = _one_currency()
    gamma = 0.05
    a, b = theory.riccati(classes, sigma, eta, gamma)
    assert abs(b[0]) < 1e-12
    s = ih.solve_currency(changes, h, dh, p_grid, sigma[0, 0], gamma, 0.0, 0.01, 0.0, eta[0], 1.0)
    assert s["converged"]
    q, v = s["q"], s["v"][:, 0]
    j0 = q.size // 2
    assert np.allclose(v, v[::-1], atol=1e-9)                           # symmetric flow, symmetric value
    for dq in (8, 16):
        slope = (v[j0 + dq + 1] - v[j0 + dq - 1]) / 2
        closed = -2 * a[0, 0] * q[j0 + dq]
        assert abs(slope - closed) < 0.05 * abs(closed)


def test_aware_of_its_impact_the_desk_trades_against_its_own_displacement_and_hedges_more_slowly():
    classes, sigma, eta, p_grid, changes, h, dh = _one_currency(1, psi=0.02)
    gamma, beta, k = 0.05, 0.0116, 0.005
    blind = ih.solve_currency(changes, h, dh, p_grid, sigma[0, 0], gamma, 0.0, beta, 0.02, eta[0], 1.0)
    aware = ih.solve_currency(changes, h, dh, p_grid, sigma[0, 0], gamma, k, beta, 0.02, eta[0], k * 200)
    assert blind["converged"] and aware["converged"]
    j0, ix0 = aware["q"].size // 2, aware["x"].size // 2
    u = aware["speed"][j0]
    assert u[0] > 0 > u[-1]                                          # buys when its selling pushed the price down
    assert np.all(np.diff(u) <= 1e-9)                                  # and less the higher the displacement
    j = j0 + 20                                                         # long 20 M, no displacement: both sell,
    assert aware["speed"][j, ix0] < 0 and blind["speed"][j, 0] < 0
    assert abs(aware["speed"][j, ix0]) < abs(blind["speed"][j, 0])    # the aware desk more slowly
