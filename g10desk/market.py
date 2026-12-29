"""The reference market from Dukascopy ticks: mids and half-spreads of the nine USD pairs on a common time grid, the
currencies' USD values, pair mids (crosses from their legs) and the covariance of currency returns."""
import datetime as dt

import numpy as np

from g10desk.data import dukascopy as dk
from g10desk.universe import CURRENCIES, PAIRS, USD_PAIRS, base, point_scale, quote

CCY = CURRENCIES[1:]                     # the nine non-USD currencies, in the order of USD_PAIRS
assert tuple(p.replace("USD", "") for p in USD_PAIRS) == CCY
PAIR_BASE = np.array([CCY.index(base(p)) if base(p) != "USD" else -1 for p in PAIRS])
PAIR_QUOTE = np.array([CCY.index(quote(p)) if quote(p) != "USD" else -1 for p in PAIRS])


def ticks(pair, day, h0, h1):
    """(ts_ms, bid, ask) in price units for UTC hours h0..h1 of `day` from the raw hourly files."""
    ts, bid, ask = [], [], []
    for h in range(h0, h1 + 1):
        hour = dk.hour_start(day, h)
        path = dk.raw_path(pair, hour)
        if not path.exists():
            raise FileNotFoundError(path)
        r = dk.records(path.read_bytes())
        ts.append(int(hour.timestamp() * 1000) + r["ms"].astype(np.int64))
        bid.append(r["bid"].astype(np.int64))
        ask.append(r["ask"].astype(np.int64))
    ts, bid, ask = np.concatenate(ts), np.concatenate(bid), np.concatenate(ask)
    order = np.argsort(ts, kind="stable")
    s = point_scale(pair)
    return ts[order], bid[order] / s, ask[order] / s


def ticks_hd(pair, day, h0, h1):
    """(ts_ms, bid, ask) in price units for UTC hours h0..h1 of `day` from the histdata Parquet (data/ticks_hd)."""
    import pyarrow.parquet as pq
    from g10desk.data import histdata as hd
    path = hd.parquet_path(pair, day)
    if not path.exists():
        raise FileNotFoundError(path)
    t = pq.read_table(path)
    ts = t["ts_ms"].to_numpy()
    lo = int(dk.hour_start(day, h0).timestamp() * 1000)
    sel = (ts >= lo - 600_000) & (ts < lo + (h1 - h0 + 1) * 3_600_000)   # ten minutes before for the first quote
    s = point_scale(pair)
    return ts[sel], t["bid"].to_numpy()[sel] / s, t["ask"].to_numpy()[sel] / s


class Window:
    """The USD pairs on a grid of `step_ms`, last quote carried forward (the first quote back-filled).
    `loader(pair, day, h0, h1)` gives (ts_ms, bid, ask): Dukascopy raw files by default, `ticks_hd` for histdata."""

    def __init__(self, day, h0, h1, step_ms=100, loader=None):
        self.day, self.h0, self.h1, self.step_ms = day, h0, h1, step_ms
        loader = ticks if loader is None else loader
        t0 = int(dk.hour_start(day, h0).timestamp() * 1000)
        self.t_ms = np.arange(t0, t0 + (h1 - h0 + 1) * 3_600_000, step_ms)
        n, p = len(self.t_ms), len(USD_PAIRS)
        self.mid, self.half_spread_bp, self.n_ticks = np.empty((n, p)), np.empty((n, p)), np.zeros(p, int)
        for j, pair in enumerate(USD_PAIRS):
            ts, bid, ask = loader(pair, day, h0, h1)
            ok = ask > bid
            ts, bid, ask = ts[ok], bid[ok], ask[ok]
            idx = np.clip(np.searchsorted(ts, self.t_ms, side="right") - 1, 0, None)
            mid = (bid + ask) / 2
            self.mid[:, j] = mid[idx]
            self.half_spread_bp[:, j] = ((ask - bid) / 2 / mid * 1e4)[idx]
            self.n_ticks[j] = len(ts)
        usd_base = np.array([p.startswith("USD") for p in USD_PAIRS])
        self.value = np.where(usd_base, 1 / self.mid, self.mid)        # USD per unit of each currency

    @property
    def seconds(self):
        return (self.t_ms - self.t_ms[0]) / 1000

    def pair_mid(self, rows=slice(None)):
        """Mids of all sixteen pairs (crosses from their legs) at the given grid rows."""
        v = self.value[rows]
        one = np.ones(v.shape[:-1] + (1,))
        vv = np.concatenate([v, one], axis=-1)                         # index -1 is USD
        return vv[..., PAIR_BASE] / vv[..., PAIR_QUOTE]

    def returns_bp(self, seconds):
        """Non-overlapping returns of the currencies' USD values over `seconds`, in bp."""
        k = int(round(seconds * 1000 / self.step_ms))
        v = self.value[::k]
        return (v[1:] / v[:-1] - 1) * 1e4

    def covariance(self, seconds=30):
        """Covariance of currency returns, bp^2 per second, from non-overlapping `seconds` returns."""
        return np.cov(self.returns_bp(seconds), rowvar=False) / seconds

    def pair_scale(self):
        """Median half-spread of each of the sixteen pairs relative to EURUSD's (crosses: the sum of their legs')."""
        hs = np.median(self.half_spread_bp, axis=0)
        hs_all = np.array([(hs[b] if b >= 0 else 0) + (hs[q] if q >= 0 else 0) for b, q in zip(PAIR_BASE, PAIR_QUOTE)])
        return hs_all / hs[0], hs


def utc_ms(day, hour, minute=0):
    return int(dt.datetime(day.year, day.month, day.day, hour, minute, tzinfo=dt.timezone.utc).timestamp() * 1000)
