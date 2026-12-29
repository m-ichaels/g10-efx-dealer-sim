"""The micro-price (Stoikov, "The micro-price: a high-frequency estimator of future prices", Quantitative Finance 18(12),
2018, 1959-1966; the method as set out in the author's slides, Imperial College, Gatheral 60 conference), on Dukascopy's
top-of-book ticks, which carry bid and ask sizes.

The state of the book at each update is X = (I, S): the imbalance I = Qb / (Qb + Qa) in n buckets and the spread S in
m states; the mid moves by k half-points. From consecutive updates, the absorbing chain
    Q_ij = P(dM = 0, X' = j | X = i),   R1_ik = P(dM = k | X = i),   R2_ij = P(dM != 0, X' = j | X = i)
gives the first-step adjustment g1 = (I - Q)^-1 R1 k (the expected next mid move) and B = (I - Q)^-1 R2, and the
micro-price is M + G*, G* = sum_{i >= 1} B^(i-1) g1. As in the slides, the estimate is symmetrised (each transition is
also counted with the imbalance mirrored and the move negated), which makes G* odd in the imbalance and the sum converge
(the slides' Theorem). Moves beyond K_MAX half-points are counted at K_MAX.
"""
import numpy as np
import pandas as pd

from g10desk.data import dukascopy as dk

N_IMB = 10
K_MAX = 10                       # half-points


def window_ticks(pair, day, h0=7, h1=21):
    """Dukascopy ticks of `pair` on `day` within [h0, h1) UTC: ts_ms, bid, ask (points), bid_vol, ask_vol, or None when
    an hour is missing."""
    ts, recs = [], []
    for h in range(h0, h1):
        hour = dk.hour_start(day, h)
        path = dk.raw_path(pair, hour)
        if path.exists():
            r = dk.records(path.read_bytes())
            ts.append(int(hour.timestamp() * 1000) + r["ms"].astype(np.int64))
            recs.append(r)
        elif not path.with_suffix(".404").exists():
            return None
    r = np.concatenate(recs)
    return pd.DataFrame({"ts_ms": np.concatenate(ts), "bid": r["bid"].astype(np.int64), "ask": r["ask"].astype(np.int64),
                         "bid_vol": r["bid_vol"].astype(float), "ask_vol": r["ask_vol"].astype(float)})


def states(df, spread_edges):
    """Per tick: imbalance bucket (0..N_IMB-1), spread state (0..m-1, by `spread_edges` in points), mid in half-points."""
    imb = df["bid_vol"].to_numpy() / np.maximum(df["bid_vol"].to_numpy() + df["ask_vol"].to_numpy(), 1e-12)
    ib = np.minimum((imb * N_IMB).astype(int), N_IMB - 1)
    spread = (df["ask"] - df["bid"]).to_numpy()
    sb = np.searchsorted(spread_edges, spread, side="right")
    mid2 = (df["ask"] + df["bid"]).to_numpy()                       # twice the mid: half-points
    return ib, sb, mid2


def estimate(frames, spread_edges):
    """G* (N_IMB, m) in half-points from a list of tick frames (consecutive updates within each), symmetrised."""
    m = len(spread_edges) + 1
    ns = N_IMB * m
    ks = np.array([k for k in range(-K_MAX, K_MAX + 1) if k != 0])
    cq, c1, c2 = np.zeros((ns, ns)), np.zeros((ns, ks.size)), np.zeros((ns, ns))
    for df in frames:
        ib, sb, mid2 = states(df, spread_edges)
        x = ib * m + sb
        dm = np.clip(np.diff(mid2), -K_MAX, K_MAX)
        xs, xn = x[:-1], x[1:]
        for flip in (False, True):                                  # the data and its mirror image
            a = ((N_IMB - 1 - ib[:-1]) * m + sb[:-1]) if flip else xs
            b = ((N_IMB - 1 - ib[1:]) * m + sb[1:]) if flip else xn
            k = -dm if flip else dm
            zero = k == 0
            np.add.at(cq, (a[zero], b[zero]), 1.0)
            np.add.at(c2, (a[~zero], b[~zero]), 1.0)
            np.add.at(c1, (a[~zero], np.searchsorted(ks, k[~zero])), 1.0)
    tot = cq.sum(1) + c2.sum(1)
    tot = np.maximum(tot, 1.0)
    Q, R1, R2 = cq / tot[:, None], c1 / tot[:, None], c2 / tot[:, None]
    inv = np.linalg.inv(np.eye(ns) - Q)
    g = inv @ R1 @ ks
    B = inv @ R2
    total, term = np.zeros(ns), g.copy()
    for _ in range(200):
        total += term
        term = B @ term
        if np.abs(term).max() < 1e-12:
            break
    return total.reshape(N_IMB, m), dict(Q=Q, R1=R1, R2=R2, g1=g.reshape(N_IMB, m), n=int(tot.sum()))


def future_moves(df, spread_edges, horizons_s=(60, 300, 600)):
    """Per tick: state (imbalance bucket, spread state) and the mid move (half-points) to the last update `h` seconds
    later, for each horizon (NaN where the window ends first)."""
    ib, sb, mid2 = states(df, spread_edges)
    ts = df["ts_ms"].to_numpy()
    out = {}
    for h in horizons_s:
        j = np.searchsorted(ts, ts + h * 1000, side="right") - 1
        mv = (mid2[j] - mid2).astype(float)
        mv[ts + h * 1000 > ts[-1]] = np.nan
        out[h] = mv
    return ib, sb, out


def request_shift_bp(st, t_ms, ticks, g_star, spread_edges, lat_rows, pair="EURUSD"):
    """The micro-price adjustment of each request of `pair` in stream `st`, bp of the mid: G* of the book state the
    ticks show at the desk's reference time (the request's row less the desk's latency, on the grid `t_ms`), over twice
    the mid (both in half-points, so the point size cancels). Zero for other pairs, for requests before the first tick,
    and for every request when `ticks` is None (an incomplete day)."""
    from g10desk.universe import PAIRS
    out = np.zeros(st["row"].size)
    sel = np.nonzero(st["pair"] == PAIRS.index(pair))[0]
    if ticks is None or len(ticks) == 0 or sel.size == 0:
        return out
    ib, sb, mid2 = states(ticks, spread_edges)
    t_ref = t_ms[np.maximum(st["row"][sel] - lat_rows, 0)]
    k = np.searchsorted(ticks["ts_ms"].to_numpy(), t_ref, side="right") - 1
    ok = k >= 0
    out[sel[ok]] = g_star[ib[k[ok]], sb[k[ok]]] / mid2[k[ok]] * 1e4
    return out
