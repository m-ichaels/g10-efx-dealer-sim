"""M4 in full: the seasonal covariance forecast and the desk's time-dependent Riccati (g10desk/seasonal.py)."""
import datetime as dt

import numpy as np

from g10desk import seasonal, theory, vr
from test_theory import random_classes


def test_har_recovers_the_coefficients_of_a_simulated_process():
    rng = np.random.default_rng(0)
    c, bd, bw, bm = 0.5, 0.35, 0.30, 0.25
    rv = list(rng.uniform(4.0, 6.0, 22))
    for _ in range(6000):
        x = np.array(rv)
        rv.append(c + bd * x[-1] + bw * x[-5:].mean() + bm * x[-22:].mean() + rng.normal(0, 0.3))
    rv = np.array(rv)[:, None]
    var, coef, sd = seasonal.har_forecast(rv)
    assert np.allclose(coef[0], [c, bd, bw, bm], atol=0.06)
    assert abs(sd[0] - 0.3) < 0.01
    f = coef[0] @ [1.0, rv[-1, 0], rv[-5:, 0].mean(), rv[-22:, 0].mean()]
    assert np.isclose(var[0], f ** 2 + sd[0] ** 2, rtol=1e-12)


def test_event_intervals_follow_each_market_clock():
    # 8:30 and 10:00 New York and 16:00 London as window intervals (07:00 UTC is interval 0)
    assert seasonal.event_intervals(dt.date(2026, 6, 17)) == [66, 84, 96]       # EDT and BST
    assert seasonal.event_intervals(dt.date(2026, 1, 15)) == [78, 96, 108]      # EST and GMT
    assert seasonal.event_intervals(dt.date(2026, 3, 18)) == [66, 84, 108]      # EDT, GMT (the US moved first)


def test_the_fff_regression_recovers_a_known_pattern():
    rng = np.random.default_rng(1)
    days = [dt.date(2026, 6, 1) + dt.timedelta(days=i) for i in range(60)]          # one clock regime throughout
    n = seasonal.FIRST5 + np.arange(seasonal.N5)
    true = np.exp(0.4 * np.cos(2 * np.pi * n / 288) + 0.2 * np.sin(4 * np.pi * n / 288))
    k = 2
    r5, rvs, truth = [], [], []
    for d in days:
        s = np.tile(true[:, None], (1, k))
        e = seasonal.event_intervals(d)[0]
        s[e] *= 2.0                                                    # the 8:30 New York interval
        s = s / np.sqrt((s ** 2).mean(axis=0))
        level = rng.uniform(20, 40, k)
        r = level / np.sqrt(seasonal.N5) * s * rng.standard_normal((seasonal.N5, k))
        r5.append(r)
        rvs.append(np.sqrt((r ** 2).sum(axis=0)))
        truth.append(s)
    p, coefs = seasonal.fff_fit(days, np.array(r5), np.array(rvs))
    est = seasonal.pattern(days[-1], p, coefs)
    assert np.abs(np.log(est / truth[-1])).mean() < 0.1
    e = seasonal.event_intervals(days[-1])[0]
    assert 1.4 < est[e, 0] / est[e - 1, 0] < 2.8                       # the event dummy carries the spike


def _desk(seed=2, d=4):
    rng = np.random.default_rng(seed)
    classes = random_classes(rng, d, n=60)
    x = rng.normal(size=(d, d))
    sigma = x @ x.T / d * 0.02 + np.eye(d) * 0.005
    eta = rng.uniform(0.05, 0.5, d)
    p = vr.pieces(classes, np.zeros(classes["lam"].size, np.int64), 1, eta, sigma, 0.01)
    return classes, sigma, eta, p


def test_the_day_riccati_stays_at_the_stationary_solution_under_a_constant_covariance():
    classes, sigma, eta, p = _desk()
    assert p["omega"] * 0.25 < 1.0                                      # RK4 well inside its stability interval
    a_s, b_s = theory.riccati(classes, sigma, eta, 0.01)
    h = np.repeat((0.005 * sigma)[None], 6, axis=0)
    a, b = seasonal._day_rk4(h, 1200, 0.25, p["n_inv"] + p["m_t"][0], p["c1_t"][0], p["t_t"][0], a_s, b_s, 400)
    assert a.shape == (19, 4, 4) and b.shape == (19, 4)
    assert np.allclose(a, a_s[None], rtol=1e-9, atol=1e-15) and np.allclose(b, b_s[None], rtol=1e-8, atol=1e-14)


def test_the_day_riccati_has_converged_in_its_step_and_tracks_the_stationary_solution():
    classes, sigma, eta, p = _desk(3)
    assert p["omega"] * 0.25 < 1.0
    scale = 1 + 0.8 * np.sin(np.linspace(0, 3, 12)) ** 2                # the covariance's level over 12 intervals
    h = 0.005 * sigma[None] * scale[:, None, None]
    a_s, b_s = theory.riccati(classes, sigma * scale[-1], eta, 0.01)
    args = (p["n_inv"] + p["m_t"][0], p["c1_t"][0], p["t_t"][0], a_s, b_s)
    a1, b1 = seasonal._day_rk4(h, 1200, 0.25, *args, 40)
    a2, b2 = seasonal._day_rk4(h, 4800, 0.0625, *args, 160)
    assert np.allclose(a1, a2, rtol=1e-7) and np.allclose(b1, b2, rtol=1e-6, atol=1e-12)
    # at the start of an interval, far from the next change, A is the stationary solution for that interval's level
    k = 2
    a_k, _ = theory.riccati(classes, sigma * scale[k], eta, 0.01)
    assert np.abs(a1[k * 30] - a_k).max() < 1e-3 * np.abs(a_k).max()
    assert np.abs(a1[k * 30] - a1[(k + 1) * 30]).max() > 1e-2 * np.abs(a_k).max()   # and it moves between intervals
