import numpy as np
import pytest

from g10desk import flow, theory
from g10desk.market import PAIR_BASE, PAIR_QUOTE
from g10desk.sim import _w_exp, run
from g10desk.universe import PAIRS

D = 9
EUR, CHF = 0, 5
EURUSD, USDCHF = PAIRS.index("EURUSD"), PAIRS.index("USDCHF")


def market(n=2_000, vol=0.0, seed=0):
    rng = np.random.default_rng(seed)
    value = np.exp(np.cumsum(rng.normal(0, vol * 1e-4, (n, D)), axis=0)) * np.linspace(0.5, 1.5, D)
    return value, np.full((n, D), 0.05)


def requests(rows, pairs, sides, sizes, u=None):
    n = len(rows)
    return dict(row=np.asarray(rows, np.int64), pair=np.asarray(pairs, np.int64), side=np.asarray(sides, np.int64),
                z=np.asarray(sizes, float), u=np.zeros(n) if u is None else np.asarray(u, float))


def go(value, psi, req, a=None, b=None, skew=False, mode=1, limit=1e9, ll=False, tol=1e9, hold=1, lat=0, mu=0.0,
       alpha=-5.0, beta=1.0, eta=0.1):
    n = req["row"].size
    full = lambda x: np.full(n, x, float)
    a = np.zeros((D, D)) if a is None else a
    b = np.zeros(D) if b is None else b
    res = run(value, psi, req["row"], req["pair"], req["side"], req["z"], req["u"], full(alpha), full(beta),
              full(alpha), full(beta), full(mu), np.full(n, ll), full(tol), PAIR_BASE, PAIR_QUOTE, a, b,
              np.full(D, eta), skew, mode, limit, 10, lat, hold, 0.1, 100)
    keys = ("status", "delta", "exec_row", "pnl", "snap_q", "snap_pnl", "spread", "inventory", "hedge_spread",
            "hedge_impact", "hedge_volume", "q_end")
    return dict(zip(keys, res))


def test_w_exp_matches_lambert_w():
    for y in (-20.0, -1.0, 0.0, 2.0, 29.0, 31.0, 400.0):
        w = _w_exp(y)
        assert w + np.log(w) == pytest.approx(y, rel=1e-12, abs=1e-12)
    assert _w_exp(3.0) == pytest.approx(theory.lambertw(np.exp(3.0)), rel=1e-13)


def test_inventory_pnl_is_the_value_change_of_the_currency_held():
    value, psi = market(vol=1.0, seed=3)
    req = requests([100], [EURUSD], [1], [10.0])          # the client buys 10m EUR: the desk is short EUR
    r = go(value, psi, req)
    assert r["status"][0] == 1
    expected = -10.0 * (value[-1, EUR] / value[100, EUR] - 1) * 1e4
    assert r["inventory"] == pytest.approx(expected, rel=1e-10)
    assert r["q_end"][EUR] == pytest.approx(-10.0 * value[-1, EUR] / value[100, EUR], rel=1e-12)


def test_back_to_back_leaves_no_position_and_pays_the_half_spread():
    value, psi = market(vol=1.0, seed=4)
    req = requests([50, 70, 90], [EURUSD, USDCHF, PAIRS.index("EURCHF")], [1, -1, 1], [10.0, 5.0, 20.0])
    r = go(value, psi, req, mode=2)
    assert np.all(r["status"] == 1)
    assert np.allclose(r["q_end"], 0, atol=1e-12)
    assert r["hedge_spread"] == pytest.approx(0.05 * (10 + 5 + 20 * 2), rel=1e-3)


@pytest.mark.parametrize("mode", [1, 2])
def test_attribution_reconciles_with_a_cash_and_holdings_ledger(mode):
    """Spread capture + inventory - hedging costs equals the P&L of an independent ledger of USD cash and currency
    units, marked at the last mids (mode 1 with no limit hit: no hedges; mode 2: every fill offset at once)."""
    value, psi = market(n=3_000, vol=0.5, seed=11)
    rng = np.random.default_rng(12)
    n = 200
    req = requests(np.sort(rng.integers(0, 2_900, n)), rng.integers(0, len(PAIRS), n), rng.choice([-1, 1], n),
                   rng.choice([1.0, 5.0, 20.0], n), rng.uniform(size=n))
    r = go(value, psi, req, mode=mode, alpha=0.0, beta=2.0, eta=0.1)
    s_usd = lambda g, i: value[g, i] if i >= 0 else 1.0
    cash, units = 0.0, np.zeros(D)                      # USD m and millions of each currency
    for k in np.nonzero(r["status"] == 1)[0]:
        g, b, q, s, z = r["exec_row"][k], PAIR_BASE[req["pair"][k]], PAIR_QUOTE[req["pair"][k]], req["side"][k], req["z"][k]
        mid = s_usd(g, b) / s_usd(g, q)
        price = mid * (1 + s * r["delta"][k] * 1e-4)    # zero latency: the reference mid is the fill's mid
        base_units = z / s_usd(g, b)
        quote_units = base_units * price
        for ccy, amount in ((b, -s * base_units), (q, s * quote_units)):
            if ccy < 0:
                cash += amount
            else:
                units[ccy] += amount
                if mode == 2:                           # offset at mid; costs booked below from the simulator
                    cash += amount * value[g, ccy]
                    units[ccy] -= amount
    ledger = (cash + units @ value[-1]) * 1e4 - r["hedge_spread"] - r["hedge_impact"]
    total = r["spread"] + r["inventory"] - r["hedge_spread"] - r["hedge_impact"]
    assert r["status"].sum() > 20
    assert total == pytest.approx(ledger, rel=1e-10, abs=1e-8)


def test_common_random_numbers_symmetric_policies_fill_the_same_requests():
    value, psi = market(vol=0.5, seed=5)
    rng = np.random.default_rng(6)
    n = 300
    req = requests(np.sort(rng.integers(0, 1_900, n)), rng.integers(0, len(PAIRS), n), rng.choice([-1, 1], n),
                   rng.choice([1.0, 5.0], n), rng.uniform(size=n))
    r1 = go(value, psi, req, mode=1, limit=20.0, alpha=0.0, beta=1.0)
    r2 = go(value, psi, req, mode=2, alpha=0.0, beta=1.0)
    assert 0 < r1["status"].sum() < n
    assert np.array_equal(r1["status"], r2["status"])
    assert np.allclose(r1["pnl"], r2["pnl"])


def test_skew_lowers_the_offer_when_long_and_crosses_through_correlation():
    value, psi = market()
    a = np.eye(D) * 1e-3
    a[EUR, CHF] = a[CHF, EUR] = 0.8e-3
    # an earlier fill makes the desk long CHF (the client sells CHF: buys USDCHF), then two EURUSD requests
    req = requests([10, 20, 20], [USDCHF, EURUSD, EURUSD], [1, 1, -1], [100.0, 1.0, 1.0])
    r = go(value, psi, req, a=a, skew=True, mode=1, alpha=0.0, beta=1.0)
    flat = go(value, psi, requests([20, 20], [EURUSD, EURUSD], [1, -1], [1.0, 1.0]), a=a, skew=True, mode=1,
              alpha=0.0, beta=1.0)
    assert r["q_end"][CHF] > 0
    assert r["delta"][1] < flat["delta"][0]            # cheaper EUR offer: long CHF is long EUR-like risk
    assert r["delta"][2] > flat["delta"][1]            # and a worse EUR bid


def test_last_look_is_symmetric_and_off_at_infinite_tolerance():
    value, psi = market()
    value[200:, EUR] *= 1 + 2e-4                        # EUR up 2 bp at row 200
    value[400:, EUR] *= 1 - 4e-4                        # then down at row 400
    req = requests([199, 199, 399, 399], [EURUSD] * 4, [1, -1, 1, -1], [1.0] * 4)
    r = go(value, psi, req, ll=True, tol=1.0, hold=1, alpha=0.0, beta=5.0)
    assert np.all(r["status"] == 2)                     # moves either way beyond tolerance are rejected
    assert r["pnl"][0] < 0 < r["pnl"][1]                # the up move would have cost the desk on the client buy
    r = go(value, psi, req, ll=True, tol=1e9, hold=1, alpha=0.0, beta=5.0)
    assert np.all(r["status"] == 1)


def test_dead_zone_stops_hedging_small_positions():
    value, psi = market()
    a = np.eye(D) * 1e-3
    small = go(value, psi, requests([10], [EURUSD], [1], [10.0]), a=a, skew=True, mode=0)
    assert small["hedge_volume"] == 0                   # |2 a q| = 0.02 bp < half-spread 0.05 bp
    big = go(value, psi, requests([10], [EURUSD], [1], [100.0]), a=a, skew=True, mode=0)
    assert big["hedge_volume"] > 0 and abs(big["q_end"][EUR]) < 100


def test_hawkes_mean_rate_and_streams_are_reproducible():
    rng = np.random.default_rng(7)
    t = flow.hawkes_times(rng, 0.05, 0.5, 1 / 30, 2e6)
    assert t.size / 2e6 == pytest.approx(0.05, rel=0.05)
    assert np.all(np.diff(t) >= 0)


def test_client_streams_repeat_per_seed_and_informed_clients_trade_with_the_future_move():
    from g10desk.market import Window
    m = object.__new__(Window)
    m.value, _ = market(n=36_000, vol=0.3, seed=21)
    m.step_ms, m.t_ms = 100, np.arange(36_000) * 100
    scale = np.ones(len(PAIRS))
    a, b = flow.stream(5, m, 1, scale), flow.stream(5, m, 1, scale)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["u"], flow.stream(6, m, 1, scale)["u"][:a["u"].size])
    mids = m.pair_mid()
    for t, tier in enumerate(flow.TIERS[:-1]):
        sel = (a["tier"] == t) & a["informed"]
        if not sel.any():
            continue
        h = int(tier["horizon"] * 10)
        rows, pairs = a["row"][sel], a["pair"][sel]
        fut = np.sign(mids[np.minimum(rows + h, len(mids) - 1), pairs] - mids[rows, pairs])
        assert np.all((fut == 0) | (a["side"][sel] == fut))
