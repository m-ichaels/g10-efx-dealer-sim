"""F7: unwinding toxic flow with partial information, arXiv:2407.04510 (g10desk/unwind.py)."""
import numpy as np
from scipy.integrate import solve_ivp

from g10desk import unwind

SCENARIO_1 = dict(T=1.0, x=0.0, theta0=0.1, p0=1.34, sigma_M=0.0063, sigma=0.1, a=-0.4, b=-0.25, d=0.01, eps=1.0,
                  beta=10.0, lam=0.1, alpha=100.0)            # Tables 1 and 2, Section 4.2


def _radau_gains(T, a, b, beta, lam, eps, alpha, m=0.0):
    """g(0) from the same Riccati equation by an implicit stiff solver (Radau, exact Jacobian) at tight tolerances."""
    F = np.zeros((5, 5))
    F[0, 1], F[0, 4], F[1, 1], F[2, 2] = 1.0, m, a, -beta
    G = np.array([1.0, b, lam, 0.0, 0.0])
    N = np.array([0.0, 0.0, 1.0, 1.0, 0.0])
    M0 = np.zeros((5, 5))
    M0[0, 0], M0[0, 3], M0[3, 0] = alpha, -0.5, -0.5

    def f(tau, y):
        M = y.reshape(5, 5)
        k = N + 2 * M @ G
        return (M @ F + F.T @ M - np.outer(k, k) / (2 * eps)).ravel()

    def jac(tau, y):
        k = N + 2 * y.reshape(5, 5) @ G
        J = np.empty((25, 25))
        for c in range(25):
            dM = np.zeros(25)
            dM[c] = 1.0
            dM = dM.reshape(5, 5)
            dk = 2 * dM @ G
            J[:, c] = (dM @ F + F.T @ dM - (np.outer(dk, k) + np.outer(k, dk)) / (2 * eps)).ravel()
        return J

    M = solve_ivp(f, (0.0, T), M0.ravel(), method="Radau", jac=jac, rtol=1e-12, atol=1e-14).y[:, -1].reshape(5, 5)
    return -(N + 2 * M @ G) / eps


def test_the_riccati_gains_match_a_stiff_reference_solver():
    """The paper's scenario 1, and the desk's regime (600 s horizon, eps 0.02, small terminal penalty) at a slow, a
    fast and no reversion of the toxicity, and with a large terminal penalty."""
    cases = [(1.0, 5_000, -0.4, -0.25, 10.0, 0.1, 1.0, 100.0, 0.0),
             (600.0, 6_000, -0.15, 0.0, 1.0, 0.0, 0.02, 8.83e-6, 0.002),
             (600.0, 6_000, -46.7, 0.0, 1.0, 0.0, 0.02, 8.83e-6, 0.001),
             (600.0, 6_000, 0.0, 0.0, 1.0, 0.0, 0.02, 8.83e-6, 0.001),
             (600.0, 6_000, -0.15, 0.0, 1.0, 0.0, 0.02, 10.0, 0.002)]
    for T, n, a, b, beta, lam, eps, alpha, m in cases:
        g = unwind.riccati(T, n, a, b, beta, lam, eps, alpha, m)[0]
        r = _radau_gains(T, a, b, beta, lam, eps, alpha, m)
        assert np.allclose(g, r, rtol=1e-9, atol=1e-15), (a, alpha, g, r)


def test_in_the_white_noise_limit_only_the_toxicity_gain_moves_and_it_vanishes():
    """A toxicity reverting far faster than the inflow fit's one-minute sampling is white noise (the 18 Jun 2026 fit of
    one currency reached a = -2.6e17 per s). The linear part's exact flow takes it at the cost of a slow one; g^X and
    g^1 do not depend on a, and g^theta falls as 1 / |a|."""
    g = {a: unwind.riccati(600.0, 6_000, a, 0.0, 1.0, 0.0, 0.02, 8.83e-6, -9.23e-5)[0] for a in (-0.15, -1e3, -2.64e17)}
    for a in (-1e3, -2.64e17):
        assert np.allclose(g[a][[0, 4]], g[-0.15][[0, 4]], rtol=1e-12, atol=0)
        assert np.isclose(g[a][1] * -a, g[-1e3][1] * 1e3, rtol=1e-6)
    s, gain = unwind.stationary_filter(-2.64e17, 2.43e6, 0.646)
    assert np.isclose(s, 2.43e6 ** 2 / (2 * 2.64e17), rtol=1e-12) and np.isclose(gain, s / 0.646 ** 2, rtol=1e-15)


def test_the_cost_of_scenario_1_is_the_papers_table_3():
    """Table 3 prints -0.09456 (partial information) and -0.09459 (full) from 10,000 paths; their standard error is
    not printed, about 0.0014 at this cost's spread."""
    c_p, se_p = unwind.simulate_cost(SCENARIO_1, 20_000, 2_000, seed=1, partial=True)
    c_f, se_f = unwind.simulate_cost(SCENARIO_1, 20_000, 2_000, seed=1, partial=False)
    assert abs(c_p - (-0.09456)) < 3 * np.hypot(se_p, 0.0014)
    assert abs(c_f - (-0.09459)) < 3 * np.hypot(se_f, 0.0014)
    assert abs(c_p - c_f) < 1e-3                                         # partial information costs little here


def test_the_filter_variance_settles_at_the_stationary_value():
    s = unwind.filter_variance(200.0, 20_000, -0.4, 0.01, 0.1)
    s_inf, gain = unwind.stationary_filter(-0.4, 0.01, 0.1)
    assert abs(s[-1] - s_inf) < 1e-12 and abs(gain - s_inf / 0.01) < 1e-12


def test_without_the_flows_feedback_the_price_level_does_not_matter():
    g = unwind.riccati(1.0, 5_000, -0.4, 0.0, 10.0, 0.1, 1.0, 100.0)
    assert np.abs(g[:, 3]).max() < 1e-10                                 # g^P = 0 when b = 0
    g_b = unwind.riccati(1.0, 5_000, -0.4, -0.25, 10.0, 0.1, 1.0, 100.0)
    assert abs(g_b[0, 3]) > 1e-2                                         # and not otherwise (the paper's g^P term)
