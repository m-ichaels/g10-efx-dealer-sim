"""The micro-price (g10desk/microprice.py) on synthetic books."""
import numpy as np
import pandas as pd

from g10desk import microprice as mp


def _book(n, seed, informative):
    """A synthetic top of book: the imbalance drawn afresh at each update; the next mid move +-1 half-point with
    probability 0.4, its up-probability equal to the imbalance when `informative` (so the micro-price adjustment is
    the next move's expectation, 0.4 (2 I - 1) half-points, and an even chance otherwise."""
    rng = np.random.default_rng(seed)
    imb = rng.uniform(0.02, 0.98, n)
    move = np.zeros(n, int)
    act = rng.uniform(size=n) < 0.4
    p_up = imb if informative else np.full(n, 0.5)
    move[act] = np.where(rng.uniform(size=act.sum()) < p_up[act], 1, -1)
    mid2 = 200_000 + np.concatenate([[0], np.cumsum(move[:-1])])
    spread = 2 - (mid2 % 2)                                             # bid + ask = mid2 in integers
    bid = (mid2 - spread) // 2
    ask = bid + spread
    return pd.DataFrame({"ts_ms": np.arange(n) * 100, "bid": bid, "ask": ask, "bid_vol": imb, "ask_vol": 1 - imb})


def test_without_information_in_the_imbalance_the_micro_price_is_the_mid():
    g, info = mp.estimate([_book(200_000, 1, False)], spread_edges=np.array([1]))
    assert np.abs(g).max() < 0.15                                        # sampling noise only, half-points


def test_an_informative_imbalance_moves_the_micro_price_towards_the_heavier_side():
    g, info = mp.estimate([_book(200_000, 2, True)], spread_edges=np.array([1]))
    col = g[:, 1]                                                        # spreads of 1 and 2 points share a state
    assert np.all(np.diff(col) > 0)                                      # rises with bid-side imbalance
    assert np.allclose(col, -col[::-1], atol=1e-9)                       # odd, by the symmetrisation
    centre = (np.arange(mp.N_IMB) + 0.5) / mp.N_IMB * 0.96 + 0.02
    assert np.allclose(col, 0.4 * (2 * centre - 1), atol=0.03)          # the next move's expectation


def test_each_eurusd_request_is_shifted_by_g_star_of_the_book_the_desk_sees():
    """A request's shift is G* of the last tick at or before its row less the latency, over twice the mid, in bp;
    other pairs, requests before the first tick and days without ticks get none."""
    from g10desk.universe import PAIRS
    eur, chf = PAIRS.index("EURUSD"), PAIRS.index("USDCHF")
    ticks = pd.DataFrame({"ts_ms": [1_000, 1_250, 1_600], "bid": [110_000, 110_001, 110_000],
                          "ask": [110_001, 110_002, 110_002], "bid_vol": [3.0, 1.0, 1.0],
                          "ask_vol": [1.0, 3.0, 1.0]})
    t_ms = 900 + 100 * np.arange(20)                                    # the desk's 100 ms grid
    st = dict(row=np.array([1, 3, 5, 5, 9], np.int64), pair=np.array([eur, eur, eur, chf, eur]))
    g_star = np.linspace(-1.0, 1.0, mp.N_IMB)[:, None] * np.array([1.0, 2.0])
    edges = np.array([1])
    out = mp.request_shift_bp(st, t_ms, ticks, g_star, edges, 1)
    ib, sb, mid2 = mp.states(ticks, edges)
    # references: row 0 (900 ms, before the first tick), row 2 (1,100: tick 0), row 4 (1,300: tick 1), row 8 (1,700: tick 2)
    want = [0.0] + [g_star[ib[k], sb[k]] / mid2[k] * 1e4 for k in (0, 1)] + [0.0, g_star[ib[2], sb[2]] / mid2[2] * 1e4]
    assert np.allclose(out, want, rtol=1e-12, atol=0.0)
    assert out[1] > 0 > out[2]                                          # bid-heavy up, ask-heavy down
    assert not mp.request_shift_bp(st, t_ms, None, g_star, edges, 1).any()
