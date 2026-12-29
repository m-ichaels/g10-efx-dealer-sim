"""The risk layer's closed-loop quantities, forecast, market scaling and selection (g10desk/overlay.py)."""
import numpy as np

from g10desk import overlay as ov, theory
from test_theory import random_classes


def _desk(seed=0, d=4):
    rng = np.random.default_rng(seed)
    classes = random_classes(rng, d=d, n=40)
    x = rng.normal(size=(d, d))
    return classes, 0.02 * (x @ x.T / d + np.eye(d)), rng.uniform(0.005, 0.02, d)


def test_scaling_a_by_s_is_the_rule_at_s_squared_gamma_and_b_moves_by_its_a_linear_part():
    classes, sigma, eta = _desk()
    a, b, b_a, s, sd = ov.closed_loop(classes, sigma, eta, 0.05)
    for k in (1.5, 2.0, 3.0):
        a_k, b_k = theory.riccati(classes, sigma, eta, 0.05 * k * k)
        assert np.allclose(a_k, k * a, rtol=1e-10)
        assert np.allclose(b_k, b + (k - 1.0) * b_a, rtol=1e-9, atol=1e-12)


def test_the_stationary_position_covariance_solves_its_lyapunov_equation():
    classes, sigma, eta = _desk(1)
    a, b, b_a, s, sd = ov.closed_loop(classes, sigma, eta, 0.05)
    _, a1, _ = theory.hamiltonian(classes["mu"], classes["alpha"], classes["beta"])
    jumps = np.einsum("k,ki,kj->ij", classes["lam"] * -a1, classes["v"], classes["v"])
    _, _, m = theory.riccati(classes, sigma, eta, 0.05, return_m=True)
    k = m @ a
    assert np.allclose(k @ s + s @ k.T, jumps, rtol=1e-9, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(s) > 0) and sd == np.sqrt(ov.DAY_S * np.trace(sigma @ s))


def _day_values(rng, vol_rows, k=9, n=14 * 36_000):
    """A day of USD values on the 100 ms grid whose one-row returns (bp) have the standard deviations vol_rows (n, k)."""
    r = rng.normal(size=(n, k)) * vol_rows * 1e-4
    r[0] = 0.0
    return np.exp(np.cumsum(r, axis=0))


def test_the_market_scaling_is_one_at_the_calibrated_level_rises_as_the_square_root_and_looks_only_back():
    rng = np.random.default_rng(3)
    n, k, var30 = 14 * 36_000, 9, np.full(9, 0.04 * 300)              # 0.2 bp a row, 300 rows a 30-second return
    flat = np.ones((168, k))
    s = ov.market_scaling(_day_values(rng, np.full((n, k), 0.2)), var30, flat, 300.0)
    assert abs(np.median(s[36_000:]) - 1.0) < 0.05                   # the calibrated level: scale 1
    vol = np.full((n, k), 0.2)
    vol[n // 2:] = 0.8                                               # variance x16 from midday
    s = ov.market_scaling(_day_values(rng, vol), var30, flat, 300.0)
    assert abs(np.median(s[n // 2 + 36_000:]) - 4.0) < 0.25          # sqrt(16)
    pattern = np.ones((168, k))
    pattern[60:72] = 2.0                                             # a scheduled hour at twice the volatility
    s = ov.market_scaling(_day_values(rng, np.full((n, k), 0.2) * np.repeat(pattern, 3000, axis=0)), var30, pattern,
                          300.0)
    assert abs(np.median(s[60 * 3000:72 * 3000]) - 2.0) < 0.1 and abs(np.median(s[:60 * 3000]) - 1.0) < 0.05
    v = _day_values(rng, np.full((n, k), 0.2))
    w = v.copy()
    w[300_000:] *= np.exp(np.cumsum(rng.normal(size=(n - 300_000, k)) * 5e-4, axis=0))
    a, b = ov.market_scaling(v, var30, flat, 300.0), ov.market_scaling(w, var30, flat, 300.0)
    assert np.array_equal(a[:300_000], b[:300_000]) and not np.array_equal(a[300_000:], b[300_000:])


def test_the_setting_with_the_most_pnl_at_the_target_internalisation_wins_and_the_bootstrap_measures_the_doubt():
    gammas = [0.01, 0.1, 1.0]
    intern = np.array([[0.9] * 20, [0.8] * 20, [0.7] * 20])          # falls with gamma
    pnl = np.array([[10.0] * 20, [8.0] * 20, [5.0] * 20])
    g, p = ov.at_internalisation(intern, pnl, gammas, 0.8)
    assert abs(g - 0.1) < 1e-12 and abs(p - 8.0) < 1e-12
    g, p = ov.at_internalisation(intern, pnl, gammas, 0.85)
    assert abs(g - np.sqrt(0.001)) < 1e-12 and abs(p - 9.0) < 1e-12  # halfway in log gamma
    assert ov.at_internalisation(intern, pnl, gammas, 0.95) == (0.01, 10.0)   # beyond the grid: its end
    rng = np.random.default_rng(1)
    better = pnl + 1.0 + rng.normal(0.0, 0.1, pnl.shape)
    i, gs, ps, wins = ov.choose(np.array([intern, intern]), np.array([pnl, better]), gammas, 0.8)
    assert i == 1 and wins[1] == 1.0 and abs(ps[1] - better[1].mean()) < 1e-12
    close = pnl + rng.normal(0.0, 3.0, pnl.shape)
    i, gs, ps, wins = ov.choose(np.array([intern, intern]), np.array([pnl, close]), gammas, 0.8)
    assert 0.0 < min(wins) and abs(sum(wins) - 1.0) < 1e-12


def test_the_half_life_estimate_is_short_when_volatility_drifts_and_long_when_it_is_constant():
    """Log volatility mean-reverting with a 15-minute half-life (persistent, smooth) is tracked best by a half-life of
    minutes; a constant variance by the longest. (Abrupt switches at unpredictable times favour a long half-life under
    QLIKE, which punishes an under-forecast far more than an over-forecast.)"""
    rng = np.random.default_rng(7)
    n, k = 1680, 9                                                   # one day of 30-second returns, nine currencies
    phi = 0.5 ** (30.0 / 900.0)
    lv = np.zeros((n, k))
    for t in range(1, n):
        lv[t] = phi * lv[t - 1] + np.sqrt(1 - phi ** 2) * rng.normal(size=k)
    drifting = rng.normal(size=(n, k)) * np.exp(lv)
    constant = rng.normal(size=(n, k))
    assert ov.best_half_life([ov.qlike_losses(drifting)]) <= 600.0
    assert ov.best_half_life([ov.qlike_losses(constant)]) >= 1200.0
    losses = np.array([[3.0, 1.0, 2.0] + [9.0] * (len(ov.HL_GRID) - 3), [1.0, 2.5, 2.0] + [9.0] * (len(ov.HL_GRID) - 3)])
    assert ov.best_half_life(losses) == ov.HL_GRID[1]                # the lowest sum over days (4.0, 3.5, 4.0, ...)
