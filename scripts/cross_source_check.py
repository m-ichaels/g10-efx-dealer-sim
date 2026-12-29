"""M0 cross-source check: histdata against Dukascopy on one window (default 28 Oct 2026, 12:00-19:59 UTC).

For each USD pair: tick counts, the median and 99th percentile of |mid difference| on a 1-second grid in bp, the
median half-spread of each source, and the lag (-10..10 s) that maximises the correlation of 1-second mid returns;
a lag of 0 confirms that histdata's EST timestamps convert to UTC by adding 5 hours.

    python scripts/cross_source_check.py [--day YYYY-MM-DD] [--hours H0-H1] [--out PATH]

The window is UTC hours H0..H1 inclusive of the day (default 2026-10-28, 12-19); the Dukascopy hourly files for it
must be in data/raw/dukascopy and the histdata month zip in data/raw/histdata. A pair with no histdata ticks inside the
window is reported with an "error" field instead of numbers. Default output: results/m0/cross_source.json.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g10desk.data import histdata as hd                               # noqa: E402
from g10desk.market import ticks as duka_ticks                        # noqa: E402
from g10desk.universe import USD_PAIRS, point_scale                   # noqa: E402

DAY, H0, H1 = dt.date(2026, 10, 28), 12, 19                           # defaults
OUT = Path(__file__).resolve().parents[1] / "results" / "m0"


def grid_mid(ts, bid, ask, grid):
    i = np.clip(np.searchsorted(ts, grid, side="right") - 1, 0, None)
    mid, half = (bid + ask) / 2, (ask - bid) / 2
    return mid[i], (half / mid * 1e4)[i]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="histdata against Dukascopy on one UTC window")
    ap.add_argument("--day", default=DAY.isoformat(), help="UTC day, YYYY-MM-DD (default %(default)s)")
    ap.add_argument("--hours", default=f"{H0}-{H1}", help="UTC hours H0-H1 inclusive (default %(default)s)")
    ap.add_argument("--out", default=str(OUT / "cross_source.json"), help="output JSON (default %(default)s)")
    a = ap.parse_args(argv)
    day = dt.date.fromisoformat(a.day)
    h0, h1 = (int(x) for x in a.hours.split("-"))
    if not 0 <= h0 <= h1 <= 23:
        ap.error("--hours must be H0-H1 with 0 <= H0 <= H1 <= 23")
    return day, h0, h1, Path(a.out)


def main(argv=None):
    day, h0, h1, out = parse_args(argv)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = int(dt.datetime(day.year, day.month, day.day, h0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    grid = np.arange(t0, t0 + (h1 - h0 + 1) * 3_600_000, 1000)
    rows = []
    for pair in USD_PAIRS:
        path = hd.zip_path(pair, day.year, day.month)
        if not path.exists():
            continue
        ts_h, b_h, a_h = hd.read_month(path, pair)
        s = point_scale(pair)
        sel = (ts_h >= grid[0] - 600_000) & (ts_h < grid[-1] + 1000)
        ts_h, b_h, a_h = ts_h[sel], b_h[sel] / s, a_h[sel] / s
        if not ((ts_h >= grid[0]) & (ts_h <= grid[-1])).any():
            rows.append(dict(pair=pair, day=day.isoformat(), hours=f"{h0}-{h1}",
                             error="no histdata ticks inside the window (the month file does not cover it)"))
            print(json.dumps(rows[-1]), flush=True)
            continue
        ts_d, b_d, a_d = duka_ticks(pair, day, h0, h1)
        m_h, hs_h = grid_mid(ts_h, b_h, a_h, grid)
        m_d, hs_d = grid_mid(ts_d, b_d, a_d, grid)
        diff = np.abs(m_h / m_d - 1) * 1e4
        r_h, r_d = np.diff(np.log(m_h)), np.diff(np.log(m_d))
        lags = range(-10, 11)
        corr = [np.corrcoef(r_h[max(0, -k):len(r_h) - max(0, k)], r_d[max(0, k):len(r_d) - max(0, -k)])[0, 1]
                for k in lags]
        best = list(lags)[int(np.nanargmax(corr))]
        rows.append(dict(pair=pair, day=day.isoformat(), hours=f"{h0}-{h1}",
                         ticks_histdata=int(((ts_h >= grid[0]) & (ts_h <= grid[-1])).sum()),
                         ticks_dukascopy=int(len(ts_d)), median_abs_diff_bp=float(np.median(diff)),
                         p99_abs_diff_bp=float(np.percentile(diff, 99)), half_spread_bp_histdata=float(np.median(hs_h)),
                         half_spread_bp_dukascopy=float(np.median(hs_d)), best_lag_s=best,
                         corr_at_best=float(np.nanmax(corr)), corr_at_0=float(corr[10])))
        print(json.dumps(rows[-1]), flush=True)
    out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
