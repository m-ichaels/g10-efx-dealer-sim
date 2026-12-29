"""M13: client orders at the WM/R fix (g10desk/fix.py)."""
import datetime as dt

import numpy as np
import pytest

from g10desk import fix

N_ROWS, FIX_ROW = 3600 + 900, 3600


def test_fix_hour_follows_uk_summer_time():
    assert fix.fix_hour_utc(dt.date(2026, 6, 17)) == 15
    assert fix.fix_hour_utc(dt.date(2026, 12, 1)) == 16
    assert fix.fix_hour_utc(dt.date(2026, 3, 28)) == 16 and fix.fix_hour_utc(dt.date(2026, 3, 29)) == 15
    assert fix.fix_hour_utc(dt.date(2026, 10, 24)) == 15 and fix.fix_hour_utc(dt.date(2026, 10, 25)) == 16


@pytest.mark.parametrize("policy,phi", [("window", 0.0), ("pre", 0.25), ("pre", 1.0), ("after", 0.0)])
def test_schedules_trade_the_whole_order_and_respect_the_pre_hedge_limit(policy, phi):
    q = fix.schedule(policy, N_ROWS, FIX_ROW, 300.0, phi)
    assert q.sum() == pytest.approx(300.0) and (q >= 0).all()
    pre = q[:FIX_ROW - fix.WINDOW_S].sum()
    assert pre <= phi * 300.0 + 1e-9
    if policy == "after":
        assert q[:FIX_ROW + fix.WINDOW_S].sum() == 0.0


def _path(seed=0, vol=0.3):
    rng = np.random.default_rng(seed)
    mid = np.exp(np.cumsum(rng.normal(0, vol * 1e-4, N_ROWS)))
    return mid / mid[0], np.full(N_ROWS, 0.4)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("policy,phi", [("window", 0.0), ("pre", 0.5), ("after", 0.0)])
def test_attribution_is_exact(side, policy, phi):
    mid, hs = _path(1)
    q = fix.schedule(policy, N_ROWS, FIX_ROW, 500.0, phi)
    r = fix.run(mid, hs, FIX_ROW, q, side, fix.Impact(kappa=0.01, theta=0.3))
    assert r["pnl"] == pytest.approx(r["client_impact"] + r["market_move"] + r["execution"], abs=1e-9)


def test_the_displacement_filter_is_the_recursion():
    """run's vectorised displacement against the plain loop x_{t+1} = (x_t + (1 - theta) kappa q_t) e^-beta."""
    rng = np.random.default_rng(3)
    q = rng.uniform(0, 2, 600)
    imp = fix.Impact(kappa=0.01, beta=0.02, theta=0.3)
    x = p = 0.0
    cost = []
    for t in range(q.size):
        cost.append(x + p + imp.kappa * q[t] / 2)
        x = (x + (1 - imp.theta) * imp.kappa * q[t]) * np.exp(-imp.beta)
        p += imp.theta * imp.kappa * q[t]
    mid = np.ones(q.size)
    r = fix.run(mid, np.zeros(q.size), 300, q, 1, imp)
    assert r["execution"] == pytest.approx(-np.sum(q * np.array(cost)) * 1e-4, rel=1e-12)


def test_without_impact_or_spread_the_client_pays_nothing_and_execution_is_free():
    mid, _ = _path(2)
    q = fix.schedule("window", N_ROWS, FIX_ROW, 500.0)
    r = fix.run(mid, np.zeros(N_ROWS), FIX_ROW, q, 1, fix.Impact(kappa=0.0))
    assert r["fix"] == r["fix0"] and r["client_impact"] == 0.0 and r["execution"] == 0.0


def test_a_decayed_pre_hedge_leaves_the_fix_alone_and_window_trading_moves_it():
    mid, hs = np.ones(N_ROWS), np.zeros(N_ROWS)
    fast = fix.Impact(kappa=0.01, beta=1.0, theta=0.0)            # half-life under a second
    pre = fix.run(mid, hs, FIX_ROW, fix.schedule("pre", N_ROWS, FIX_ROW, 500.0, 1.0), 1, fast)
    assert pre["client_impact"] == pytest.approx(0.0, abs=1e-12)
    slow = fix.Impact(kappa=0.01, beta=1000 / 86_400, theta=0.0)
    window = fix.run(mid, hs, FIX_ROW, fix.schedule("window", N_ROWS, FIX_ROW, 500.0), 1, slow)
    assert window["client_impact"] > 0.0                         # the desk's buying raises the fix the client pays
    sell = fix.run(mid, hs, FIX_ROW, fix.schedule("window", N_ROWS, FIX_ROW, 500.0), -1, slow)
    assert sell["client_impact"] == pytest.approx(window["client_impact"], rel=1e-12)
