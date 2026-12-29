import numpy as np
import pytest

from g10desk import desk


def stats_from_returns(r, hs, seconds=3600.0, day=None):
    return desk.DayStats(day, len(r), r.sum(axis=0), r.T @ r, hs, np.zeros(16), seconds)


def test_pooled_covariance_equals_the_direct_covariance_of_all_returns():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(9, 9))
    chunks = [rng.multivariate_normal(np.zeros(9), x @ x.T / 9, size=n) + 0.1 for n in (300, 500, 250)]
    hs = np.linspace(0.1, 0.9, 9)
    cal = desk.calibrate([stats_from_returns(r, hs) for r in chunks])
    direct = np.cov(np.vstack(chunks), rowvar=False) / (desk.RET_ROWS * desk.STEP_MS / 1000)
    assert np.allclose(cal.sigma, direct, rtol=1e-10, atol=1e-14)
    assert cal.pair_scale[0] == pytest.approx(1.0)
    assert np.allclose(cal.eta, desk.ETA0 * hs / hs[0])
    assert np.all(cal.pair_vol > 0)


def test_desk_path_reproduces_the_prototype_on_real_data():
    """desk.simulate (run2, neutral world) against experiment.Desk.simulate (sim.run) with the same calibration and
    stream on the prototype's first hours: every output identical."""
    import datetime as dt
    from g10desk import experiment as ex, flow
    from g10desk.data import dukascopy as dk
    from g10desk.market import Window
    from g10desk.universe import USD_PAIRS
    day = dt.date(2026, 10, 28)
    if not all(dk.raw_path(p, dk.hour_start(day, h)).exists() for p in USD_PAIRS for h in (12, 13)):
        pytest.skip("prototype data not downloaded")
    market = Window(day, 12, 13, 100)
    old = ex.Desk(market, 36_000)
    cal = desk.Calibration(old.sigma, old.hs, old.pair_scale, old.pair_vol, old.eta, old.la_rate, old.alpha, old.beta, ())
    st = flow.stream(3, market, ex.LAT, old.pair_scale, 36_000)
    for p_old, p_new in zip(old.policies(), desk.policies(cal)):
        r_old = old.simulate(st, p_old, 36_000)
        r_new = desk.simulate(market, cal, st, p_new, start=36_000)
        for key in ("status", "delta", "exec_row", "pnl", "snap_q", "snap_pnl", "spread", "inventory", "hedge_volume"):
            assert np.array_equal(np.asarray(r_old[key]), np.asarray(r_new[key])), (p_old.name, key)


def test_calibration_median_spreads_and_latency_arbitrage_rate():
    hs_days = [np.full(9, 0.1), np.full(9, 0.3), np.full(9, 0.2)]
    stats = []
    for i, hs in enumerate(hs_days):
        st = stats_from_returns(np.random.default_rng(i).normal(size=(50, 9)), hs, seconds=100.0)
        st.la_onsets = np.full(16, 10.0)
        stats.append(st)
    cal = desk.calibrate(stats)
    assert np.allclose(cal.hs, 0.2)
    fire = desk.flow.TIERS[desk.flow.LA]["fire"]
    assert np.allclose(cal.la_rate, 30 * fire / 300.0)
