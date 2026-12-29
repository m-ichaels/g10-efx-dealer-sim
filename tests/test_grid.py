"""The grid-resolution robustness runs (docs/method.md, Grid resolution): with every time-based setting in milliseconds,
the desk on the 10 ms grid over a market held constant for each 100 ms is the desk on the 100 ms grid."""
from types import SimpleNamespace

import numpy as np
import pytest

from g10desk import desk
from g10desk.universe import PAIRS


@pytest.fixture
def restore_grid():
    yield
    desk.set_grid(100, 100, 100)


def _setup(seed=5, n=3_000, k=400):
    rng = np.random.default_rng(seed)
    value = np.exp(np.cumsum(rng.normal(0, 0.5e-4, (n, 9)), axis=0)) * np.linspace(0.5, 1.5, 9)
    psi = np.full((n, 9), 0.05)
    r = rng.normal(0, 0.5, (500, 9))
    cal = desk.calibrate([desk.DayStats(None, len(r), r.sum(axis=0), r.T @ r, np.linspace(0.04, 0.2, 9), np.zeros(16),
                                        3600.0)])
    st = dict(row=np.sort(rng.integers(0, n - 20, k)).astype(np.int64), pair=rng.integers(0, len(PAIRS), k),
              side=rng.choice([-1, 1], k).astype(np.int64), z=rng.choice([1.0, 5.0, 20.0], k), u=rng.uniform(size=k),
              u_rep=rng.uniform(size=k), tier=rng.integers(0, 6, k).astype(np.int64))
    return SimpleNamespace(value=value, half_spread_bp=psi), cal, st


def test_a_market_held_for_100_ms_runs_the_same_desk_on_the_10_ms_grid(restore_grid):
    market, cal, st = _setup()
    mu = np.full((6, len(PAIRS)), 0.1)
    pols = desk.policies(cal, gamma=0.1, mu=mu) + [desk.memory_policy(cal, gamma=0.1, mu=mu),
                                                   desk.vr_policy(cal, gamma=0.1, mu=mu, level="sf_noise")]
    coarse = [desk.simulate(market, cal, st, p) for p in pols]
    desk.set_grid(10, 100, 100)
    fine_market = SimpleNamespace(value=np.repeat(market.value, 10, axis=0),
                                  half_spread_bp=np.repeat(market.half_spread_bp, 10, axis=0))
    fine_st = dict(st, row=st["row"] * 10)
    for p, a in zip(pols, coarse):
        b = desk.simulate(fine_market, cal, fine_st, p)
        assert np.array_equal(a["status"], b["status"]), p.name
        assert np.array_equal(np.where(a["exec_row"] >= 0, a["exec_row"] * 10, -1), b["exec_row"]), p.name
        for key in ("delta", "pnl", "snap_q", "snap_pnl"):
            assert np.allclose(a[key], b[key], rtol=1e-9, atol=1e-9), (p.name, key)
        for key in ("spread", "inventory", "hedge_spread", "hedge_impact", "hedge_volume"):
            assert a[key] == pytest.approx(b[key], rel=1e-9, abs=1e-9), (p.name, key)
