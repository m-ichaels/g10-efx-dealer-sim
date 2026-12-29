"""The multi-currency impact-aware quadratic value (g10desk/impact_lq.py)."""
import numpy as np
import scipy.optimize as so

from g10desk import impact_hjb as ih, impact_lq as il, theory
from test_theory import random_classes
from test_impact_hjb import _one_currency


def _desk(seed=0, d=4):
    rng = np.random.default_rng(seed)
    classes = random_classes(rng, d=d, n=40)
    x = rng.normal(size=(d, d))
    sigma = 0.02 * (x @ x.T / d + np.eye(d))
    eta = rng.uniform(0.005, 0.02, d)
    kappa = rng.uniform(0.002, 0.008, d)
    return classes, sigma, eta, kappa


def test_without_impact_the_position_block_is_the_closed_form():
    classes, sigma, eta, _ = _desk()
    a, b = theory.riccati(classes, sigma, eta, 0.05)
    s = il.riccati(classes, sigma, eta, 0.05, np.zeros(4), 0.0116)
    assert np.allclose(s["p"][:4, :4], a, rtol=1e-8, atol=1e-12)
    assert np.allclose(s["b"][:4], b, rtol=1e-8, atol=1e-12)


def test_the_quadratic_value_solves_the_expanded_hjb_and_the_mean_state_relaxes():
    classes, sigma, eta, kappa = _desk(1)
    for theta in (0.0, 0.3):
        args = (classes, sigma, eta, 0.05, kappa, 0.0116)
        s = il.riccati(*args, theta=theta)
        assert s["residual"] < 1e-9 and np.all(s["rates"].real < 0)
        rng = np.random.default_rng(2)
        base = il.hjb_rhs(np.zeros(8), *args, s["p"], s["b"], theta=theta)
        scale = abs(il.hjb_rhs(np.r_[np.full(4, 20.0), np.zeros(4)], *args, np.zeros((8, 8)), np.zeros(8),
                               theta=theta))
        for _ in range(20):
            y = np.r_[rng.normal(0, 20, 4), rng.normal(0, 0.5, 4)]
            assert abs(il.hjb_rhs(y, *args, s["p"], s["b"], theta=theta) - base) < 1e-8 * scale


def test_one_currency_matches_the_numerical_hjb_near_zero_inventory():
    """Against F6's policy iteration (exact quote Hamiltonians, no spread) on one currency: the value's slopes in q and
    x near zero, up to the quadratic expansion's higher orders and the grid (1 M, 15 impact points)."""
    classes, sigma, eta, p_grid, changes, h, dh = _one_currency(1)
    gamma, rho, k = 0.05, 0.0116, 0.005
    num = ih.solve_currency(changes, h, dh, p_grid, sigma[0, 0], gamma, k, rho, 0.0, eta[0], k * 200)
    assert num["converged"]
    s = il.riccati(classes, sigma, eta, gamma, np.array([k]), rho)
    blind = ih.solve_currency(changes, h, dh, p_grid, sigma[0, 0], gamma, 0.0, rho, 0.0, eta[0], 1.0)["v"][:, 0]
    p = s["p"]
    q, x, v = num["q"], num["x"], num["v"]
    j0, i0 = q.size // 2, x.size // 2
    for dq in (6, 12):                                                  # 4.3% and 2.5% apart; the blind value 18-20%
        j = j0 + dq
        slope_q = (v[j + 1, i0] - v[j - 1, i0]) / 2
        slope_x = (v[j, i0 + 1] - v[j, i0 - 1]) / (x[i0 + 1] - x[i0 - 1])
        assert abs(slope_q + 2 * p[0, 0] * q[j]) < 0.05 * abs(2 * p[0, 0] * q[j])
        assert abs(slope_x + 2 * p[1, 0] * q[j]) < 0.05 * abs(2 * p[1, 0] * q[j])
        assert abs((blind[j + 1] - blind[j - 1]) / 2 + 2 * p[0, 0] * q[j]) > 0.15 * abs(2 * p[0, 0] * q[j])


def test_the_hedge_maximises_its_one_second_objective():
    classes, sigma, eta, kappa = _desk(3)
    s = il.riccati(classes, sigma, eta - kappa / 2, 0.05, kappa, 0.0116)
    ctl = il.controls(s["p"], s["b"], kappa, eta, 1.0)
    assert np.all(np.linalg.eigvalsh(ctl["h"]) > 0)
    psi = np.full(4, 0.3)
    rng = np.random.default_rng(4)
    for _ in range(10):
        q, x = rng.normal(0, 30, 4), rng.normal(0, 0.3, 4)
        c = ctl["cq"] @ q + ctl["cx"] @ x + ctl["c0"]
        obj = lambda v: -(c @ v - v @ ctl["h"] @ v - psi @ np.abs(v))
        v = il.hedge(ctl, q, x, psi)
        best = so.minimize(obj, v + rng.normal(0, 1, 4), method="Nelder-Mead",
                           options=dict(xatol=1e-10, fatol=1e-12, maxiter=20000))
        assert obj(v) <= best.fun + 1e-9
        p, d = s["p"], 4                                                 # c is the HJB's execution signal at (q, x)
        grad = -2 * p @ np.r_[q, x] - s["b"]
        assert np.allclose(c, grad[:d] + kappa * grad[d:] + kappa * q)


def test_aware_of_its_impact_the_desk_buys_back_its_own_selling_and_skews_quotes_with_the_displacement():
    classes, sigma, eta, kappa = _desk(5)
    s = il.riccati(classes, sigma, eta - kappa / 2, 0.05, kappa, 0.0116)
    ctl = il.controls(s["p"], s["b"], kappa, eta, 1.0)
    zero = np.zeros(4)
    for i in range(4):
        x = zero.copy()
        x[i] = -0.5                                                     # its selling pushed currency i down
        c = ctl["cq"] @ zero + ctl["cx"] @ x + ctl["c0"]
        c0 = ctl["c0"]
        assert c[i] > c0[i]                                             # more inclined to buy it back
        v = np.zeros(4)
        v[i] = 5.0                                                      # a client sells it to the desk: cheaper to take
        assert il.shadow(ctl, zero, x, v, 5.0) < il.shadow(ctl, zero, zero, v, 5.0)
