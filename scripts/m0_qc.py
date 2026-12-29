"""M0 data-quality checks on the histdata Parquet store (data/ticks_hd), outputs under results/m0/.

    python scripts/m0_qc.py status                     what is converted, what is cached
    python scripts/m0_qc.py units [--pairs ..] [--periods ..] [--force]     checks 1-7 per (pair, period)
    python scripts/m0_qc.py triangular [--crosses ..] [--periods ..]        check 8
    python scripts/m0_qc.py determinism                                     check 9
    python scripts/m0_qc.py tzscan                                          offset scan behind check 10
    python scripts/m0_qc.py report                     assemble every CSV, JSON and figure from the caches
    python scripts/m0_qc.py all                        units, triangular, determinism, tzscan, report

A "unit" is one pair and one period: "year" (1 Nov 2025 to the end of the data) or one stress month. Units are cached
in data/m0_cache keyed by the Parquet files' size and mtime, so a re-run only redoes what changed. Timestamps are the
store's UTC throughout (histdata's stamps shifted by the offset measured for each trading week, g10desk/data/histdata.py);
see the tzscan and weekend_gaps outputs for how far that matches the clock.

Definitions (fixed here so that the tables can be read without the code)
- Expected hours: Monday to Thursday all 24 UTC hours, Friday 00:00-20:59, Saturday none, Sunday from 22:00 UTC, or from
  21:00 UTC on Sundays in [second Sunday of March, first Sunday of November) (US daylight saving).
- 1-second grid: second s carries the last tick with ts <= s * 1000 ms (the first tick stands in for the seconds
  before it); a day's grid runs from the second of its first tick to the second of its last tick, and never across days.
- Half-spread in bp: (ask - bid) / (ask + bid) * 1e4. Medians over time are time-weighted (taken over grid seconds).
- Spike: a 1-second mid return larger than 10 standard deviations of the 1-second returns in the surrounding hour (30
  minutes either side, leaving out the return itself and the two seconds either side of it) after which the mid
  gets back at least half of the move at one of the next 2 seconds. A window with no other price change has standard
  deviation 0, so any such move that reverts counts.
- Rollover: per grid minute 20:30-23:29 UTC, Monday to Friday ("mon_fri") and Monday to Thursday ("mon_thu"), grouped by
  US daylight saving of the day (us_dst, us_std; us_dst is also split by UK summer time).
- Profiles: weekdays only; 5-minute buckets of the UTC day; return = mid at the end of the bucket over the mid at its
  start (the last bucket ends at 23:59:59); standard deviation across days (ddof 1).
- UK summer time: from the last Sunday of March to the last Sunday of October (the WM/R 4 pm London fix is then 15:00
  UTC, else 16:00 UTC).
- Triangular gap: (cross mid / (leg1 mid ** e1 * leg2 mid ** e2) - 1) * 1e4 bp on seconds where all three pairs
  have a quote that day; threshold = half the cross's median quoted spread (bp of mid) on the same seconds.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                         # noqa: E402
import calendar                                                         # noqa: E402
import datetime as dt                                                   # noqa: E402
import hashlib                                                          # noqa: E402
import json                                                             # noqa: E402
import pickle                                                           # noqa: E402
import shutil                                                           # noqa: E402
import sys                                                              # noqa: E402
import time                                                             # noqa: E402
import warnings                                                         # noqa: E402
from pathlib import Path                                                # noqa: E402

import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402
import pyarrow.parquet as pq                                            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk.data import histdata as hd                                 # noqa: E402
from g10desk.universe import CROSSES, PAIRS, USD_PAIRS, legs, point_scale   # noqa: E402

OUT = ROOT / "results" / "m0"
CACHE = ROOT / "data" / "m0_cache"
UNIT_VERSION = 3                                  # bump when the logic of a unit changes (invalidates the caches)
TRI_VERSION = 2
YEAR = (dt.date(2025, 11, 1), dt.date(2026, 10, 31))
STRESS = ("2015-01", "2016-10", "2024-08", "2025-04")
PERIODS = ("year",) + STRESS
HOLIDAYS = {dt.date(2025, 12, 25): "Christmas Day", dt.date(2026, 1, 1): "New Year's Day",
            dt.date(2026, 4, 3): "Good Friday"}
EPOCH = dt.date(1970, 1, 1)
DAY_MS, HOUR_MS = 86_400_000, 3_600_000
SPIKE_NSIG, SPIKE_HALF_WINDOW, SPIKE_EXCLUDE, SPIKE_HORIZON, SPIKE_REVERT = 10.0, 1800, 2, 2, 0.5
ROLL_START, ROLL_END = 20 * 3600 + 30 * 60, 23 * 3600 + 30 * 60          # seconds of the UTC day
BUCKET = 300
BIG_GAP_S = 900
SESSIONS = (("Tokyo", 0, 9), ("London", 7, 16), ("New York", 12, 21))      # UTC hours, as specified
TRI_WINDOWS = (("all_hours", 0, 24), ("utc_07_21", 7, 21))


# ---------------------------------------------------------------------------------------------------------------------
# calendar rules

def nth_sunday(year, month, n):
    """The n-th Sunday of the month (n = 1, 2, ...) or the last one (n = -1)."""
    if n > 0:
        first = dt.date(year, month, 1)
        return first + dt.timedelta(days=(6 - first.weekday()) % 7 + 7 * (n - 1))
    last = dt.date(year, month, calendar.monthrange(year, month)[1])
    return last - dt.timedelta(days=(last.weekday() - 6) % 7)


def us_dst(day):
    """True when New York is on daylight saving at 17:00 local on `day`: [2nd Sunday of March, 1st Sunday of November)."""
    return nth_sunday(day.year, 3, 2) <= day < nth_sunday(day.year, 11, 1)


def uk_summer(day):
    """True when London is on summer time at 16:00 local on `day`: [last Sunday of March, last Sunday of October)."""
    return nth_sunday(day.year, 3, -1) <= day < nth_sunday(day.year, 10, -1)


def expected_hours_of_day(day):
    """Boolean array over the 24 UTC hours of `day` in which ticks are expected (see the module docstring)."""
    row = np.zeros(24, bool)
    wd = day.weekday()
    if wd <= 3:
        row[:] = True
    elif wd == 4:
        row[:21] = True
    elif wd == 6:
        row[(21 if us_dst(day) else 22):] = True
    return row


def expected_hour(day, hour):
    return bool(expected_hours_of_day(day)[hour])


def expected_matrix(days):
    return np.array([expected_hours_of_day(d) for d in days], dtype=bool).reshape(len(days), 24)


def daterange(a, b):
    return [a + dt.timedelta(days=i) for i in range((b - a).days + 1)]


def month_of(day):
    return f"{day.year:04d}-{day.month:02d}"


def day_index(day):
    return (day - EPOCH).days


def period_range(period, data_end=None):
    if period == "year":
        return YEAR[0], (min(YEAR[1], data_end) if data_end else YEAR[1])
    y, m = (int(x) for x in period.split("-"))
    return dt.date(y, m, 1), dt.date(y, m, calendar.monthrange(y, m)[1])


def utc_str(ts_ms, ms=False):
    t = pd.to_datetime(np.asarray(ts_ms, dtype=np.int64), unit="ms")
    return t.strftime("%Y-%m-%d %H:%M:%S.%f").str[:23] if ms else t.strftime("%Y-%m-%d %H:%M:%S")


def hhmm(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


# ---------------------------------------------------------------------------------------------------------------------
# data access and the 1-second grid

def pair_days(pair):
    """{date: (path, size, mtime_ns)} for the pair's Parquet store."""
    folder = hd.TICKS / pair
    out = {}
    if folder.exists():
        with os.scandir(folder) as it:
            for e in it:
                if e.name.startswith(pair + "_") and e.name.endswith(".parquet"):
                    try:
                        day = dt.date.fromisoformat(e.name[len(pair) + 1:-len(".parquet")])
                    except ValueError:
                        continue
                    st = e.stat()
                    out[day] = (e.path, st.st_size, st.st_mtime_ns)
    return out


def read_ticks(path):
    t = pq.read_table(path, columns=["ts_ms", "bid", "ask"])
    return (t.column("ts_ms").to_numpy(), t.column("bid").to_numpy().astype(np.float64),
            t.column("ask").to_numpy().astype(np.float64))


def second_grid(ts, bid, ask):
    """(first_second, mid, half_spread_bp) on a 1-second grid, last quote carried forward.

    Element k belongs to epoch second first_second + k; its quote is the last tick with ts <= 1000 * second. The grid
    runs from the second of the first tick to the second of the last tick. mid is in the input's price unit.
    """
    s0, s1 = int(ts[0] // 1000), int(ts[-1] // 1000)
    sec = np.arange(s0, s1 + 1, dtype=np.int64)
    idx = np.searchsorted(ts, sec * 1000, side="right") - 1
    np.maximum(idx, 0, out=idx)
    b, a = bid[idx], ask[idx]
    return s0, (a + b) / 2, (a - b) / (a + b) * 1e4


# ---------------------------------------------------------------------------------------------------------------------
# check 5: spikes

def detect_spikes(mid, nsig=SPIKE_NSIG, half_window=SPIKE_HALF_WINDOW, exclude=SPIKE_EXCLUDE, horizon=SPIKE_HORIZON,
                  revert=SPIKE_REVERT, min_count=20):
    """Spikes in a series of mids on a 1-second grid.

    A return r[t] = (mid[t] - mid[t-1]) / mid[t-1] (in bp) is a spike when |r[t]| > nsig * sigma[t] and, at one of the
    next `horizon` seconds, the mid has given back at least `revert` of the move: (mid[t] - mid[t+k]) / (mid[t] -
    mid[t-1]) >= revert. sigma[t] is the sample standard deviation of the returns within `half_window` seconds either
    side of t, leaving out t and `exclude` seconds either side (so a spike and its reversal do not inflate their own
    threshold). sigma = 0 (nothing else moved) makes any non-zero move exceed the threshold.
    Returns a dict of equal-length arrays: t (grid index of the jump), size_bp, sigma_bp, nsigma, direction (+1/-1),
    reverted (largest share of the move given back within the horizon), mid_before, mid_at.
    """
    x = np.asarray(mid, dtype=np.float64)
    n = len(x)
    keys = ("t", "size_bp", "sigma_bp", "nsigma", "direction", "reverted", "mid_before", "mid_at")
    empty = {k: np.empty(0, np.int64 if k == "t" else np.float64) for k in keys}
    if n < 2 * exclude + 4:
        return empty
    r = np.diff(x) / x[:-1] * 1e4
    m = len(r)
    c1 = np.concatenate(([0.0], np.cumsum(r)))
    c2 = np.concatenate(([0.0], np.cumsum(r * r)))
    j = np.arange(m)
    lo, hi = np.maximum(j - half_window, 0), np.minimum(j + half_window, m - 1)
    elo, ehi = np.maximum(j - exclude, 0), np.minimum(j + exclude, m - 1)
    cnt = (hi - lo + 1) - (ehi - elo + 1)
    s1 = (c1[hi + 1] - c1[lo]) - (c1[ehi + 1] - c1[elo])
    s2 = (c2[hi + 1] - c2[lo]) - (c2[ehi + 1] - c2[elo])
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (s2 - s1 * s1 / cnt) / (cnt - 1)
        sigma = np.sqrt(np.maximum(var, 0.0))
        sigma[cnt < min_count] = np.nan
        size = np.abs(r)
        cand = np.nonzero(size > nsig * sigma)[0]
    if not len(cand):
        return empty
    t = cand + 1                                                        # grid index where the new level first shows
    move = x[t] - x[t - 1]
    best = np.full(len(t), -np.inf)
    for k in range(1, horizon + 1):
        ok = t + k < n
        frac = np.full(len(t), -np.inf)
        frac[ok] = (x[t[ok]] - x[t[ok] + k]) / move[ok]
        best = np.maximum(best, frac)
    keep = best >= revert
    t, cand, best, move = t[keep], cand[keep], best[keep], move[keep]
    with np.errstate(divide="ignore", invalid="ignore"):
        nsg = size[cand] / sigma[cand]
    return dict(t=t, size_bp=size[cand], sigma_bp=sigma[cand], nsigma=nsg, direction=np.sign(move), reverted=best,
                mid_before=x[t - 1], mid_at=x[t])


# ---------------------------------------------------------------------------------------------------------------------
# check 8: triangular consistency (pure functions; the file handling is in run_triangular)

def triangular_gap(cross_mid, leg_mids, exponents):
    """Gap in bp between a cross's mid and the product of its legs' mids raised to their exponents.

    cross_mid, leg_mids (a pair of arrays) are in price units; exponents as returned by universe.legs.
    """
    implied = leg_mids[0] ** exponents[0] * leg_mids[1] ** exponents[1]
    return (np.asarray(cross_mid) / implied - 1.0) * 1e4


def gap_stats(gap, spread_bp):
    """Median, 1st and 99th percentile of the gap, and the share of seconds where |gap| exceeds half the cross's median
    quoted spread (spread_bp: quoted spread of the cross in bp of mid, same length as gap)."""
    gap = np.asarray(gap, dtype=np.float64)
    spread_bp = np.asarray(spread_bp, dtype=np.float64)
    if not len(gap):
        return dict(n_seconds=0)
    p01, med, p99 = np.percentile(gap, [1, 50, 99])
    thr = 0.5 * float(np.median(spread_bp))
    return dict(n_seconds=int(len(gap)), gap_median_bp=float(med), gap_p01_bp=float(p01), gap_p99_bp=float(p99),
                median_quoted_spread_bp=2 * thr, threshold_bp=thr,
                share_abs_gap_above_threshold=float(np.mean(np.abs(gap) > thr)))


# ---------------------------------------------------------------------------------------------------------------------
# one day of one pair

def analyse_day(day, ts, bid, ask, scale):
    """Counters, spikes and (Mon-Fri) the second-level arrays of one pair-day."""
    n = len(ts)
    didx = day_index(day)
    sod_ms = ts - didx * DAY_MS
    inside = (sod_ms >= 0) & (sod_ms < DAY_MS)
    hrs = np.bincount((sod_ms[inside] // HOUR_MS).astype(np.int64), minlength=24)
    dts = np.diff(ts)
    rec = dict(date=day, weekday=day.weekday(), n_ticks=int(n), first_ts=int(ts[0]), last_ts=int(ts[-1]),
               n_ms_nonzero=int(np.count_nonzero(ts % 1000)), n_locked=int(np.count_nonzero(ask == bid)),
               n_crossed=int(np.count_nonzero(ask < bid)), n_outside_day=int(n - inside.sum()),
               n_unsorted=int(np.count_nonzero(dts < 0)), max_gap_s=float(dts.max() / 1000) if n > 1 else 0.0)
    for h in range(24):
        rec[f"h{h:02d}"] = int(hrs[h])
    gaps = [(int(ts[i]), int(ts[i + 1])) for i in np.nonzero(dts >= BIG_GAP_S * 1000)[0]]
    s0, mid, hs = second_grid(ts, bid, ask)
    rec["grid_seconds"] = int(len(mid))
    sp = detect_spikes(mid)
    rec["n_spikes"] = int(len(sp["t"]))
    spikes = None
    if rec["n_spikes"]:
        spikes = pd.DataFrame(dict(date=day, ts_ms=(s0 + sp["t"]) * 1000, direction=sp["direction"].astype(int),
                                   size_bp=sp["size_bp"], sigma_bp=sp["sigma_bp"], nsigma=sp["nsigma"],
                                   reverted=sp["reverted"], mid_before=sp["mid_before"] / scale,
                                   mid_at=sp["mid_at"] / scale))
    wk = None
    if day.weekday() < 5:
        off = s0 - didx * 86400
        hs_day = np.full(86_400, np.nan, np.float32)
        mid_day = np.full(86_400, np.nan)
        k = min(len(mid), 86_400 - off)
        hs_day[off:off + k] = hs[:k]
        mid_day[off:off + k] = mid[:k]
        starts = np.arange(86_400 // BUCKET) * BUCKET
        ends = np.minimum(starts + BUCKET, 86_399)
        ret5 = ((mid_day[ends] / mid_day[starts] - 1.0) * 1e4).astype(np.float32)
        sod = (ts % DAY_MS) // 1000
        sel = (sod >= ROLL_START) & (sod < ROLL_END)
        rt = np.bincount((sod[sel] - ROLL_START) // 60, minlength=(ROLL_END - ROLL_START) // 60)
        wk = dict(hs=hs_day, ret5=ret5, roll_ticks=rt.astype(np.int32))
    return rec, spikes, wk, gaps


def _nanmedian_cols(a):
    """Median and count of non-NaN values along axis 1."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=1), np.count_nonzero(~np.isnan(a), axis=1)


def rollover_table(pair, period, wk_days, hs_stack, tick_stack):
    """Median half-spread (bp) and median ticks per minute for 20:30-23:29 UTC, by day group."""
    nmin = (ROLL_END - ROLL_START) // 60
    rows = []
    if not len(wk_days):
        return pd.DataFrame(rows)
    roll = hs_stack[:, ROLL_START:ROLL_END].reshape(len(wk_days), nmin, 60)
    dst = np.array([us_dst(d) for d in wk_days])
    mon_thu = np.array([d.weekday() <= 3 for d in wk_days])
    allrows = np.ones(len(wk_days), bool)
    plan = [("us_dst", dst, "mon_fri", allrows), ("us_dst", dst, "mon_thu", mon_thu),
            ("us_std", ~dst, "mon_fri", allrows), ("us_std", ~dst, "mon_thu", mon_thu)]
    for group, gmask, wset, wmask in plan:
        sel = gmask & wmask
        if not sel.any():
            continue
        a = roll[sel].transpose(1, 0, 2).reshape(nmin, -1)
        med, nobs = _nanmedian_cols(a)
        tk = np.median(tick_stack[sel], axis=0)
        for k in range(nmin):
            rows.append(dict(pair=pair, period=period, group=group, weekday_set=wset,
                             minute_utc=hhmm(ROLL_START // 60 + k), n_days=int(sel.sum()), n_seconds=int(nobs[k]),
                             median_half_spread_bp=med[k], median_ticks_per_minute=tk[k]))
    return pd.DataFrame(rows)


def profile_table(pair, period, wk_days, hs_stack, ret_stack):
    """Median half-spread and std of 5-minute returns by 5-minute bucket of the UTC day, weekdays, by UK season."""
    nb = 86_400 // BUCKET
    rows = []
    if not len(wk_days):
        return pd.DataFrame(rows)
    uks = np.array([uk_summer(d) for d in wk_days])
    for season, smask in (("all", np.ones(len(wk_days), bool)), ("uk_summer", uks), ("uk_winter", ~uks)):
        if not smask.any():
            continue
        d = int(smask.sum())
        a = hs_stack[smask].reshape(d, nb, BUCKET).transpose(1, 0, 2).reshape(nb, -1)
        med, nobs = _nanmedian_cols(a)
        r = ret_stack[smask].astype(np.float64)
        nret = np.count_nonzero(~np.isnan(r), axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(r, axis=0, ddof=1)
        sd[nret < 2] = np.nan
        for b in range(nb):
            m0 = b * BUCKET // 60
            rows.append(dict(pair=pair, period=period, season=season, bucket_start_utc=hhmm(m0), n_days=d,
                             n_seconds=int(nobs[b]), n_returns=int(nret[b]), median_half_spread_bp=med[b],
                             std_return_5min_bp=sd[b], tokyo=0 <= m0 < 9 * 60, london=7 * 60 <= m0 < 16 * 60,
                             new_york=12 * 60 <= m0 < 21 * 60, wmr_fix_bucket_uk_summer=m0 == 15 * 60,
                             wmr_fix_bucket_uk_winter=m0 == 16 * 60))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# units: checks 1-7 for one pair and one period

def signature(parts):
    h = hashlib.sha1()
    for p in parts:
        h.update(repr(p).encode())
    return h.hexdigest()


def unit_files(pair, period):
    a, b = period_range(period)
    files = pair_days(pair)
    return {d: v for d, v in files.items() if a <= d <= b}


def unit_signature(files, version=UNIT_VERSION):
    return signature([version] + [(str(d), v[1], v[2]) for d, v in sorted(files.items())])


def cache_path(kind, name):
    return CACHE / f"{kind}_{name}.pkl"


def load_cached(path, sig):
    if path.exists():
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if obj.get("signature") == sig:
            return obj
    return None


def run_unit(pair, period, force=False, log=print):
    """Run checks 1-7 for one pair and period (cached). Returns the unit dict, or None when there is no Parquet."""
    files = unit_files(pair, period)
    if not files:
        return None
    sig = unit_signature(files)
    cp = cache_path("unit", f"{pair}_{period}")
    if not force:
        got = load_cached(cp, sig)
        if got is not None:
            return got
    t0 = time.monotonic()
    scale = point_scale(pair)
    recs, spike_parts, gaps, wk_days, hs_list, ret_list, tick_list = [], [], [], [], [], [], []
    for day in sorted(files):
        ts, bid, ask = read_ticks(files[day][0])
        if not len(ts):
            continue
        rec, spikes, wk, g = analyse_day(day, ts, bid, ask, scale)
        recs.append(rec)
        if spikes is not None:
            spike_parts.append(spikes)
        gaps.extend((day, a, b) for a, b in g)
        if wk is not None:
            wk_days.append(day)
            hs_list.append(wk["hs"])
            ret_list.append(wk["ret5"])
            tick_list.append(wk["roll_ticks"])
    table = pd.DataFrame(recs)
    spikes = (pd.concat(spike_parts, ignore_index=True) if spike_parts else
              pd.DataFrame(columns=["date", "ts_ms", "direction", "size_bp", "sigma_bp", "nsigma", "reverted",
                                    "mid_before", "mid_at"]))
    gaps = pd.DataFrame(gaps, columns=["date", "start_ts", "end_ts"])
    if wk_days:
        hs_stack, ret_stack, tick_stack = np.stack(hs_list), np.stack(ret_list), np.stack(tick_list)
        roll = rollover_table(pair, period, wk_days, hs_stack, tick_stack)
        prof = profile_table(pair, period, wk_days, hs_stack, ret_stack)
    else:
        roll = prof = pd.DataFrame()
    unit = dict(pair=pair, period=period, signature=sig, version=UNIT_VERSION, table=table, spikes=spikes, gaps=gaps,
                rollover=roll, profile=prof, seconds=time.monotonic() - t0)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(cp, "wb") as f:
        pickle.dump(unit, f)
    log(f"unit {pair} {period}: {len(table)} days, {int(table['n_ticks'].sum())} ticks, "
        f"{len(spikes)} spikes, {unit['seconds']:.1f} s")
    return unit


# ---------------------------------------------------------------------------------------------------------------------
# triangular consistency: one cross and one period

def run_triangular(cross, period, force=False, log=print):
    (p1, e1), (p2, e2) = legs(cross)
    fc, f1, f2 = pair_days(cross), pair_days(p1), pair_days(p2)
    a, b = period_range(period)
    days = sorted(d for d in fc if a <= d <= b and d in f1 and d in f2)
    if not days:
        return None
    sig = signature([TRI_VERSION] + [(str(d), fc[d][1:], f1[d][1:], f2[d][1:]) for d in days])
    cp = cache_path("tri", f"{cross}_{period}")
    if not force:
        got = load_cached(cp, sig)
        if got is not None:
            return got
    t0 = time.monotonic()
    sc, s1, s2 = point_scale(cross), point_scale(p1), point_scale(p2)
    acc, daily = {}, []                                                  # (month, window) -> [gaps, spreads, days]
    for day in days:
        grids = []
        for pair, files, s in ((cross, fc, sc), (p1, f1, s1), (p2, f2, s2)):
            ts, bid, ask = read_ticks(files[day][0])
            if not len(ts):
                break
            g0, mid, hs = second_grid(ts, bid, ask)
            grids.append((g0, mid / s, hs))
        if len(grids) < 3:
            continue
        lo = max(g[0] for g in grids)
        hi = min(g[0] + len(g[1]) - 1 for g in grids)
        if hi < lo:
            continue
        cut = [(g[1][lo - g[0]:hi - g[0] + 1], g[2][lo - g[0]:hi - g[0] + 1]) for g in grids]
        gap = triangular_gap(cut[0][0], (cut[1][0], cut[2][0]), (e1, e2)).astype(np.float32)
        spread = (2 * cut[0][1]).astype(np.float32)
        sod = np.arange(lo, hi + 1) % 86_400
        for wname, h0, h1 in TRI_WINDOWS:
            sel = (sod >= h0 * 3600) & (sod < h1 * 3600)
            if sel.any():
                slot = acc.setdefault((month_of(day), wname), [[], [], 0])
                slot[0].append(gap[sel])
                slot[1].append(spread[sel])
                slot[2] += 1
                g, sp = np.abs(gap[sel]), spread[sel]
                daily.append(dict(cross=cross, date=day.isoformat(), window=wname, n_seconds=int(sel.sum()),
                                  gap_median_bp=float(np.median(gap[sel])), abs_gap_p99_bp=float(np.percentile(g, 99)),
                                  abs_gap_max_bp=float(g.max()), median_quoted_spread_bp=float(np.median(sp)),
                                  share_abs_gap_above_half_spread=float(np.mean(g > 0.5 * np.median(sp)))))
    rows = []
    for (month, wname), (gp, sp, nd) in sorted(acc.items()):
        st = gap_stats(np.concatenate(gp), np.concatenate(sp))
        rows.append(dict(cross=cross, period=period, month=month, window=wname, legs=f"{p1}^{e1} * {p2}^{e2}",
                         n_days=nd, **st))
    out = dict(cross=cross, period=period, signature=sig, version=TRI_VERSION, table=pd.DataFrame(rows),
               daily=pd.DataFrame(daily), seconds=time.monotonic() - t0)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(cp, "wb") as f:
        pickle.dump(out, f)
    log(f"triangular {cross} {period}: {len(days)} days, {out['seconds']:.1f} s")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# check 9: determinism

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def determinism(pair="EURUSD", months=((2026, 2), (2026, 3)), log=print):
    """Convert one pair's months twice into temporary folders and compare the Parquet files' SHA-256 hashes (and the
    store's own files for the same days). The first of the first month is not written (needs the previous month)."""
    t0 = time.monotonic()
    tmp = CACHE / "determinism_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    store = hd.TICKS
    raw = tmp / "raw"
    for y, m in months:
        src = hd.zip_path(pair, y, m)
        dst = raw / pair / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    hashes = {}
    saved = (hd.RAW, hd.TICKS)
    try:
        for run in ("a", "b"):
            hd.RAW, hd.TICKS = raw, tmp / f"ticks_{run}"
            hd.convert([pair], log=lambda *a, **k: None)
            hashes[run] = {p.name: file_sha256(p) for p in sorted((hd.TICKS / pair).glob("*.parquet"))}
    finally:
        hd.RAW, hd.TICKS = saved
    a, b = hashes["a"], hashes["b"]
    differ = sorted(n for n in set(a) | set(b) if a.get(n) != b.get(n))
    vs_store, missing_store = [], []
    for n, h in a.items():
        sp = store / pair / n
        if not sp.exists():
            missing_store.append(n)
        elif file_sha256(sp) != h:
            vs_store.append(n)
    combined = {r: hashlib.sha256("".join(f"{n}:{h}\n" for n, h in sorted(hh.items())).encode()).hexdigest()
                for r, hh in hashes.items()}
    import pyarrow
    res = dict(pair=pair, months=[f"{y}-{m:02d}" for y, m in months], parquet_files_per_run=[len(a), len(b)],
               identical_between_runs=not differ and len(a) > 0, files_differing_between_runs=differ,
               compared_with_store=len(a) - len(missing_store), identical_to_store=not vs_store and not missing_store,
               files_differing_from_store=vs_store, files_missing_in_store=missing_store,
               combined_sha256_run_a=combined["a"], combined_sha256_run_b=combined["b"],
               first_file=min(a) if a else None, last_file=max(a) if a else None, pyarrow=pyarrow.__version__,
               seconds=round(time.monotonic() - t0, 1))
    shutil.rmtree(tmp, ignore_errors=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "determinism.json").write_text(json.dumps(res, indent=1))
    log(f"determinism {pair}: identical_between_runs={res['identical_between_runs']} "
        f"identical_to_store={res['identical_to_store']} ({res['parquet_files_per_run']} files)")
    return res


# ---------------------------------------------------------------------------------------------------------------------
# offset scan behind check 10

def tz_scan(day=dt.date(2026, 6, 17), h0=12, h1=13, pairs=USD_PAIRS, log=print):
    """Correlation of 1-second mid returns between Dukascopy (UTC by construction) and the histdata Parquet read at a
    time shift of -3 h .. +3 h in 5-minute steps, refined to the second around the best shift. A shift of +3600 s means
    the stored histdata timestamps are one hour later than the true UTC time."""
    from g10desk.market import ticks as duka_ticks
    t0 = int(dt.datetime(day.year, day.month, day.day, h0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    grid = np.arange(t0, t0 + (h1 - h0 + 1) * HOUR_MS, 1000)

    def at(ts, b, a, g):
        i = np.clip(np.searchsorted(ts, g, side="right") - 1, 0, None)
        return ((b + a) / 2)[i]

    rows = []
    for pair in pairs:
        row = dict(pair=pair, day=day.isoformat(), hours=f"{h0}-{h1}")
        path = hd.parquet_path(pair, day)
        try:
            ts_d, b_d, a_d = duka_ticks(pair, day, h0, h1)
        except FileNotFoundError as e:
            rows.append({**row, "error": f"Dukascopy file missing: {e}"})
            continue
        if not path.exists():
            rows.append({**row, "error": f"no histdata Parquet for {day}"})
            continue
        ts_h, b_h, a_h = read_ticks(path)
        s = point_scale(pair)
        b_h, a_h = b_h / s, a_h / s
        m_d = at(ts_d, b_d, a_d, grid)
        r_d = np.diff(np.log(m_d))

        def corr(shift_s):
            m_h = at(ts_h, b_h, a_h, grid + shift_s * 1000)
            r_h = np.diff(np.log(m_h))
            return float(np.corrcoef(r_h, r_d)[0, 1]) if r_h.std() > 0 and r_d.std() > 0 else float("nan")

        coarse = {sh: corr(sh) for sh in range(-3 * 3600, 3 * 3600 + 1, 300)}
        best0 = max(coarse, key=lambda k: -2 if np.isnan(coarse[k]) else coarse[k])
        fine = {sh: corr(sh) for sh in range(best0 - 30, best0 + 31)}
        best = max(fine, key=lambda k: -2 if np.isnan(fine[k]) else fine[k])
        m_h = at(ts_h, b_h, a_h, grid + best * 1000)
        diff = np.abs(m_h / m_d - 1) * 1e4
        win = (ts_h >= grid[0] + best * 1000) & (ts_h <= grid[-1] + best * 1000)
        top = sorted(coarse.items(), key=lambda kv: -2 if np.isnan(kv[1]) else -kv[1])[:3]
        rows.append({**row, "best_shift_s": int(best), "corr_at_best": fine[best], "corr_at_zero_shift": coarse[0],
                     "best_coarse_shifts_min_corr": [[sh // 60, round(c, 4)] for sh, c in top],
                     "median_abs_mid_diff_bp_at_best": float(np.median(diff)),
                     "p99_abs_mid_diff_bp_at_best": float(np.percentile(diff, 99)),
                     "share_seconds_identical_mid_at_best": float(np.mean(diff < 1e-9)),
                     "ticks_dukascopy": int(len(ts_d)), "ticks_histdata_at_best_shift": int(win.sum()),
                     "ticks_histdata_unshifted_window": int(((ts_h >= grid[0]) & (ts_h <= grid[-1])).sum())})
        log(f"tzscan {pair}: best shift {best:+d} s, corr {fine[best]:.4f}, corr at 0 {coarse[0]:.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"tz_scan_{day.strftime('%Y%m%d')}.json").write_text(json.dumps(rows, indent=1))
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# assembling the tables

def load_units(pairs=PAIRS, periods=PERIODS, log=print):
    """Cached units whose signature still matches the Parquet files; stale or missing ones are reported in `status`."""
    units, status = {}, []
    for pair in pairs:
        for period in periods:
            files = unit_files(pair, period)
            row = dict(pair=pair, period=period, parquet_days=len(files),
                       first_day=min(files).isoformat() if files else "", last_day=max(files).isoformat() if files else "")
            if not files:
                row.update(state="no_parquet")
            else:
                got = load_cached(cache_path("unit", f"{pair}_{period}"), unit_signature(files))
                if got is None:
                    row.update(state="not_run_or_stale")
                else:
                    units[(pair, period)] = got
                    row.update(state="ok")
            status.append(row)
    return units, pd.DataFrame(status)


def load_tri(crosses=CROSSES, periods=PERIODS):
    out = {}
    for cross in crosses:
        (p1, _), (p2, _) = legs(cross)
        fc, f1, f2 = pair_days(cross), pair_days(p1), pair_days(p2)
        for period in periods:
            a, b = period_range(period)
            days = sorted(d for d in fc if a <= d <= b and d in f1 and d in f2)
            if not days:
                continue
            sig = signature([TRI_VERSION] + [(str(d), fc[d][1:], f1[d][1:], f2[d][1:]) for d in days])
            got = load_cached(cache_path("tri", f"{cross}_{period}"), sig)
            if got is not None:
                out[(cross, period)] = got
    return out


def data_end_of(units):
    ends = [u["table"]["date"].max() for (p, per), u in units.items() if per == "year" and len(u["table"])]
    return max(ends) if ends else YEAR[1]


def coverage_tables(units, data_end):
    """coverage.csv rows, coverage_missing.csv rows and the per-day QC rows (daily_qc.csv)."""
    cov, miss, daily = [], [], []
    for pair in PAIRS:
        for period in PERIODS:
            a, b = period_range(period, data_end)
            days = daterange(a, b)
            E = expected_matrix(days)
            hol = np.array([d in HOLIDAYS for d in days])
            months = np.array([month_of(d) for d in days])
            u = units.get((pair, period))
            if u is None:
                for m in dict.fromkeys(months):
                    idx = months == m
                    cov.append(dict(pair=pair, period=period, month=m, row_type="month", status="not_available",
                                    expected_hours=int(E[idx].sum())))
                continue
            tab = u["table"].set_index("date")
            H = np.zeros((len(days), 24), np.int64)
            have_file = np.zeros(len(days), bool)
            for i, d in enumerate(days):
                if d in tab.index:
                    H[i] = tab.loc[d, [f"h{h:02d}" for h in range(24)]].to_numpy(dtype=np.int64)
                    have_file[i] = True
            P = H > 0
            groups = [(m, months == m, "month") for m in dict.fromkeys(months)]
            if period == "year":
                groups.append(("year", np.ones(len(days), bool), "period_total"))
            for m, idx, rtype in groups:
                exp = int(E[idx].sum())
                got = int((E & P)[idx].sum())
                nh = idx & ~hol
                exp_nh, got_nh = int(E[nh].sum()), int((E & P)[nh].sum())
                miss_mask = E & ~P
                cov.append(dict(
                    pair=pair, period=period, month=m, row_type=rtype, status="ok", expected_hours=exp,
                    hours_with_ticks=got, share=got / exp if exp else np.nan, expected_hours_excl_holidays=exp_nh,
                    hours_with_ticks_excl_holidays=got_nh, share_excl_holidays=got_nh / exp_nh if exp_nh else np.nan,
                    missing_hours=exp - got, missing_hours_on_holidays=int(miss_mask[idx & hol].sum()),
                    missing_hours_no_day_file=int(miss_mask[idx & ~have_file].sum()),
                    missing_hours_other=int(miss_mask[idx & ~hol & have_file].sum()),
                    unexpected_hours_with_ticks=int((~E & P)[idx].sum()), days_with_file=int(have_file[idx].sum()),
                    ticks=int(H[idx].sum())))
            for i, d in enumerate(days):
                if have_file[i]:
                    r = tab.loc[d]
                    first_h = int((r["first_ts"] % DAY_MS) // HOUR_MS)
                    last_h = int((r["last_ts"] % DAY_MS) // HOUR_MS)
                else:
                    first_h = last_h = None
                for h in np.nonzero(E[i] & ~P[i])[0]:
                    if not have_file[i]:
                        reason = "no_day_file"
                    elif h < first_h:
                        reason = "before_first_tick_of_day"
                    elif h > last_h:
                        reason = "after_last_tick_of_day"
                    else:
                        reason = "gap_between_ticks"
                    miss.append(dict(pair=pair, hour_utc=f"{d.isoformat()}T{h:02d}:00Z", month=month_of(d),
                                     weekday=d.strftime("%a"), holiday=HOLIDAYS.get(d, ""), reason=reason))
                if have_file[i]:
                    r = tab.loc[d]
                    daily.append(dict(
                        pair=pair, date=d.isoformat(), weekday=d.strftime("%a"), holiday=HOLIDAYS.get(d, ""),
                        ticks=int(r["n_ticks"]), first_tick_utc=utc_str([r["first_ts"]])[0],
                        last_tick_utc=utc_str([r["last_ts"]])[0], expected_hours=int(E[i].sum()),
                        expected_hours_with_ticks=int((E[i] & P[i]).sum()),
                        unexpected_hours_with_ticks=int((~E[i] & P[i]).sum()), max_gap_min=r["max_gap_s"] / 60,
                        share_ms_nonzero=r["n_ms_nonzero"] / r["n_ticks"], crossed_or_locked=int(r["n_locked"] + r["n_crossed"]),
                        spikes=int(r["n_spikes"])))
    return pd.DataFrame(cov), pd.DataFrame(miss), pd.DataFrame(daily)


def month_frame(units, key_cols=("pair", "period")):
    """One row per pair-day over all units with the month added."""
    parts = []
    for (pair, period), u in units.items():
        t = u["table"].copy()
        t.insert(0, "pair", pair)
        t.insert(1, "period", period)
        t["month"] = [month_of(d) for d in t["date"]]
        parts.append(t)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def simple_tables(days):
    """resolution, crossed and ticks_per_day tables from the per-day frame."""
    g = days.groupby(["pair", "period", "month"], sort=True)
    res = g.agg(ticks=("n_ticks", "sum"), ticks_ms_nonzero=("n_ms_nonzero", "sum"), days=("date", "count")).reset_index()
    res["share_ms_nonzero"] = res["ticks_ms_nonzero"] / res["ticks"]
    crs = g.agg(ticks=("n_ticks", "sum"), locked=("n_locked", "sum"), crossed=("n_crossed", "sum")).reset_index()
    crs["crossed_or_locked"] = crs["locked"] + crs["crossed"]
    crs["share_crossed_or_locked"] = crs["crossed_or_locked"] / crs["ticks"]
    rows = []
    hcols = [f"h{h:02d}" for h in range(24)]
    for (pair, period, month), d in g:
        wk = d[d["weekday"] < 5]
        sun = d[d["weekday"] == 6]
        for kind, sub in (("weekday_total", wk), ("sunday_total", sun)):
            if len(sub):
                rows.append(dict(pair=pair, period=period, month=month, kind=kind, hour_utc="", n_days=len(sub),
                                 median_ticks=float(sub["n_ticks"].median()), mean_ticks=float(sub["n_ticks"].mean())))
        for h in range(24):
            if len(wk):
                rows.append(dict(pair=pair, period=period, month=month, kind="weekday_hour_of_day", hour_utc=h,
                                 n_days=len(wk), median_ticks=float(wk[hcols[h]].median()),
                                 mean_ticks=float(wk[hcols[h]].mean())))
    return res, crs, pd.DataFrame(rows)


def spike_tables(units, days):
    parts = []
    for (pair, period), u in units.items():
        s = u["spikes"].copy()
        s.insert(0, "pair", pair)
        s.insert(1, "period", period)
        s["month"] = [month_of(d) for d in s["date"]]
        parts.append(s)
    sp = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    base = days.groupby(["pair", "period", "month"]).agg(grid_seconds=("grid_seconds", "sum")).reset_index()
    if len(sp):
        agg = sp.groupby(["pair", "period", "month"]).agg(
            n_spikes=("size_bp", "size"), n_up=("direction", lambda x: int((x > 0).sum())),
            n_down=("direction", lambda x: int((x < 0).sum())), median_size_bp=("size_bp", "median"),
            p90_size_bp=("size_bp", lambda x: float(np.percentile(x, 90))), max_size_bp=("size_bp", "max")).reset_index()
        tab = base.merge(agg, how="left", on=["pair", "period", "month"])
    else:
        tab = base.assign(n_spikes=0, n_up=0, n_down=0, median_size_bp=np.nan, p90_size_bp=np.nan, max_size_bp=np.nan)
    for c in ("n_spikes", "n_up", "n_down"):
        tab[c] = tab[c].fillna(0).astype(int)
    tab["spikes_per_million_seconds"] = tab["n_spikes"] / tab["grid_seconds"] * 1e6
    top = pd.DataFrame()
    if len(sp):
        sp = sp.sort_values("size_bp", ascending=False)
        top = sp.groupby(["pair", "period"], sort=True).head(20).copy()
        top = top.sort_values(["pair", "period", "size_bp"], ascending=[True, True, False])
        top["rank"] = top.groupby(["pair", "period"]).cumcount() + 1
        top["utc"] = utc_str(top["ts_ms"].to_numpy(), ms=False)
        top = top[["pair", "period", "rank", "utc", "direction", "size_bp", "sigma_bp", "nsigma", "reverted",
                   "mid_before", "mid_at"]]
    return tab, top


def weekend_table(units, data_end):
    rows = []
    for (pair, period), u in units.items():
        a, b = period_range(period, data_end)
        tab = u["table"].set_index("date")
        for d in daterange(a, b):
            if d.weekday() != 5:
                continue
            fri, sun = d - dt.timedelta(days=1), d + dt.timedelta(days=1)
            if sun > b:
                continue
            note = []
            last_fri = tab.loc[fri, "last_ts"] if fri in tab.index else None
            first_sun = tab.loc[sun, "first_ts"] if sun in tab.index else None
            if last_fri is None:
                note.append("friday_outside_data" if fri < a else "no_friday_file")
            if first_sun is None:
                note.append("no_sunday_file")
            # the market closes Friday and opens Sunday at 17:00 New York time: 21:00 UTC in US daylight saving, else 22:00
            open_h, close_h = (21 if us_dst(sun) else 22), (21 if us_dst(fri) else 22)
            rule_open = int(dt.datetime(sun.year, sun.month, sun.day, open_h, tzinfo=dt.timezone.utc).timestamp() * 1000)
            rule_close = int(dt.datetime(fri.year, fri.month, fri.day, close_h, tzinfo=dt.timezone.utc).timestamp() * 1000)
            open_delay = (first_sun - rule_open) / 60_000 if first_sun is not None else np.nan
            close_delay = (last_fri - rule_close) / 60_000 if last_fri is not None else np.nan
            rows.append(dict(
                pair=pair, period=period, saturday=d.isoformat(),
                last_friday_tick_utc=utc_str([last_fri], ms=True)[0] if last_fri is not None else "",
                first_sunday_tick_utc=utc_str([first_sun], ms=True)[0] if first_sun is not None else "",
                gap_hours=(first_sun - last_fri) / HOUR_MS if last_fri is not None and first_sun is not None else np.nan,
                us_dst=us_dst(sun), uk_summer=uk_summer(sun), rule_open_utc=f"{open_h:02d}:00",
                rule_close_utc=f"{close_h:02d}:00", open_delay_min=open_delay, close_delay_min=close_delay,
                open_clock_off=bool(abs(open_delay) >= 30) if not np.isnan(open_delay) else False,
                close_clock_off=bool(abs(close_delay) >= 30) if not np.isnan(close_delay) else False,
                note=";".join(note)))
    return pd.DataFrame(rows)


def sim_day_table(units, data_end):
    """One row per Monday-Friday of the year period: how many of the nine USD pairs have ticks in every UTC hour of the
    simulation's 07:00-21:00 trading day (hours 07-20), and which pair-hours are empty."""
    a, b = period_range("year", data_end)
    usd = [p for p in USD_PAIRS if (p, "year") in units]
    if not usd:
        return pd.DataFrame()
    cols = [f"h{k:02d}" for k in range(7, 21)]
    tabs = {p: units[(p, "year")]["table"].set_index("date") for p in usd}
    rows = []
    for d in daterange(a, b):
        if d.weekday() >= 5:
            continue
        bad, with_file = {}, 0
        for p in usd:
            if d in tabs[p].index:
                with_file += 1
                h = tabs[p].loc[d, cols].to_numpy(dtype=np.int64)
                empty = [7 + i for i, v in enumerate(h) if v == 0]
            else:
                empty = list(range(7, 21))
            if empty:
                bad[p] = empty
        rows.append(dict(date=d.isoformat(), weekday=d.strftime("%a"), holiday=HOLIDAYS.get(d, ""),
                         usd_pairs_checked=len(usd), usd_pairs_with_file=with_file,
                         usd_pairs_complete_07_21=len(usd) - len(bad), complete_all_nine=len(usd) == 9 and not bad,
                         empty_pair_hours_07_21=sum(len(v) for v in bad.values()),
                         empty=";".join(f"{p}:{','.join(str(h) for h in v)}" for p, v in bad.items())))
    return pd.DataFrame(rows)


def gap_table(units, data_end):
    """Gaps of at least BIG_GAP_S between consecutive ticks inside the week (within a day or across midnight)."""
    rows = []
    for (pair, period), u in units.items():
        tab = u["table"]
        parts = [(r.date, r.start_ts, r.end_ts) for r in u["gaps"].itertuples()]
        by = tab.set_index("date")
        for d in by.index:
            nxt = d + dt.timedelta(days=1)
            if nxt in by.index:
                parts.append((d, int(by.loc[d, "last_ts"]), int(by.loc[nxt, "first_ts"])))
        for d, s, e in parts:
            if e - s < BIG_GAP_S * 1000:
                continue
            sd = dt.datetime.fromtimestamp(s / 1000, dt.timezone.utc)
            ed = dt.datetime.fromtimestamp(e / 1000, dt.timezone.utc)
            weekend = (ed.date() - sd.date()).days >= 1 and (sd.weekday() in (4, 5) or ed.weekday() in (5, 6)) and \
                (ed - sd) > dt.timedelta(hours=24)
            rows.append(dict(pair=pair, period=period, start_utc=sd.strftime("%Y-%m-%d %H:%M:%S"),
                             end_utc=ed.strftime("%Y-%m-%d %H:%M:%S"), gap_minutes=(e - s) / 60_000,
                             start_weekday=sd.strftime("%a"), weekend_closure=bool(weekend)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# figures

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"                                   # categorical slots 1 and 2, validated in light mode
STRIP = {"Tokyo": "#7d7b75", "London": "#aeada4", "New York": "#d0cfc6"}   # neutral tints for the session strips


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
                         "axes.axisbelow": True, "xtick.labelsize": 7, "ytick.labelsize": 7})
    return plt


def _panels(plt, n):
    """A grid of small panels (3 columns up to 9 panels, else 4); returns the figure and one axes per panel."""
    ncols = 4 if n > 9 else 3
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.3 * nrows + 1.7), dpi=120, squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax in axes.ravel()[:n]:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    return fig, axes.ravel()[:n]


def _header(fig, title, subtitle, notes=(), legends=()):
    """Title, subtitle, notes and legend rows stacked from the top edge (inches, so the layout is size-independent);
    returns the top of the panel area as a figure fraction."""
    height = fig.get_figheight()
    y = 0.10
    fig.text(0.008, 1 - y / height, title, ha="left", va="top", fontsize=11, color=INK, fontweight="semibold")
    y += 0.30
    fig.text(0.008, 1 - y / height, subtitle, ha="left", va="top", fontsize=8, color=INK2)
    y += 0.24
    for note in notes:
        fig.text(0.008, 1 - y / height, note, ha="left", va="top", fontsize=8, color=INK2)
        y += 0.22
    for handles, ncol in legends:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.004, 1 - y / height), ncol=ncol, frameon=False,
                   fontsize=8, labelcolor=INK2, borderaxespad=0, borderpad=0, handlelength=1.6, columnspacing=1.6)
        y += 0.26
    return 1 - (y + 0.10) / height


def _session_handles():
    from matplotlib.patches import Patch
    return [Patch(facecolor=STRIP[n], label=f"{n} {h0:02d}-{h1:02d} UTC") for n, h0, h1 in SESSIONS]


def _sessions_strip(ax):
    """Three thin bars above the panel, one row per session, drawn at the session's UTC hours."""
    from matplotlib.patches import Rectangle
    for i, (name, h0, h1) in enumerate(SESSIONS):
        ax.add_patch(Rectangle((h0, 1.015 + 0.045 * i), h1 - h0, 0.035, transform=ax.get_xaxis_transform(),
                               clip_on=False, facecolor=STRIP[name], linewidth=0))


def _log_axis(ax):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=12))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def fig_rollover(rollover, path, data_end):
    """Median half-spread per minute 20:30-23:29 UTC, Mon-Fri, one panel per pair, US DST against standard time."""
    plt = _mpl()
    from matplotlib.lines import Line2D
    df = rollover[(rollover["period"] == "year") & (rollover["weekday_set"] == "mon_fri")
                  & rollover["group"].isin(["us_dst", "us_std"])]
    pairs = [p for p in PAIRS if p in set(df["pair"])]
    if not pairs:
        return False
    fig, axes = _panels(plt, len(pairs))
    for ax, pair in zip(axes, pairs):
        for group, color in (("us_std", ORANGE), ("us_dst", BLUE)):
            d = df[(df["pair"] == pair) & (df["group"] == group)]
            if len(d):
                x = np.array([int(m[:2]) * 60 + int(m[3:]) for m in d["minute_utc"]]) / 60
                ax.plot(x, d["median_half_spread_bp"], color=color, lw=1.2, solid_capstyle="round")
        for hh in (21, 22):
            ax.axvline(hh, color=AXIS, lw=0.8)
        ax.set_xlim(20.5, 23.5)
        ax.set_xticks([20.5, 21, 21.5, 22, 22.5, 23, 23.5])
        ax.set_xticklabels(["20:30", "21:00", "21:30", "22:00", "22:30", "23:00", "23:30"], fontsize=6.5)
        ax.set_title(pair, loc="left", fontsize=9, color=INK, fontweight="semibold", pad=4)
    handles = [Line2D([0], [0], color=BLUE, lw=1.6, label="US daylight saving days (from 8 Mar 2026)"),
               Line2D([0], [0], color=ORANGE, lw=1.6, label="US standard time days (to 7 Mar 2026)"),
               Line2D([0], [0], color=AXIS, lw=1.0, label="21:00 and 22:00 UTC")]
    end = f"{data_end.day} {data_end.strftime('%b %Y')}"
    top = _header(fig, "Median half-spread by minute around the 17:00 New York rollover, Monday to Friday",
                  f"histdata ticks, 1 Nov 2025 - {end}; last quote carried forward on a 1-second grid, median over all "
                  "seconds of the minute and all days; timestamps as stored (UTC)",
                  notes=["17:00 New York is 21:00 UTC in US daylight saving and 22:00 UTC in standard time."],
                  legends=[(handles, 3)])
    fig.supxlabel("UTC time of day (hh:mm)", fontsize=9, color=INK2)
    fig.supylabel("median half-spread (bp of mid)", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, top))
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_profile(profile, column, ylabel, title, path, data_end, by_season=False, log_y=False):
    """One panel per pair: `column` by 5-minute bucket of the UTC day, Mon-Fri, sessions marked above each panel.
    all weekdays pooled (one line per pair, both candidate fix times drawn) or split by UK season (two lines)."""
    plt = _mpl()
    from matplotlib.lines import Line2D
    df = profile[profile["period"] == "year"]
    pairs = [p for p in PAIRS if p in set(df["pair"])]
    if not pairs:
        return False
    fig, axes = _panels(plt, len(pairs))
    for ax, pair in zip(axes, pairs):
        seasons = (("uk_winter", ORANGE, 16), ("uk_summer", BLUE, 15)) if by_season else (("all", BLUE, None),)
        for season, color, fix_h in seasons:
            d = df[(df["pair"] == pair) & (df["season"] == season)]
            if not len(d):
                continue
            x = np.array([int(m[:2]) * 60 + int(m[3:]) for m in d["bucket_start_utc"]]) / 60
            ax.plot(x, d[column], color=color, lw=1.0, solid_capstyle="round")
            if by_season:
                ax.axvline(fix_h, color=color, lw=0.7, alpha=0.8)
        if not by_season:
            for hh in (15, 16):
                ax.axvline(hh, color=INK2, lw=0.7, alpha=0.5)
        if log_y:
            _log_axis(ax)
        else:
            ax.set_ylim(bottom=0)
        _sessions_strip(ax)
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 3))
        ax.set_title(pair, loc="left", fontsize=9, color=INK, fontweight="semibold", pad=24)
    end = f"{data_end.day} {data_end.strftime('%b %Y')}"
    sub = (f"histdata ticks, Monday to Friday, 1 Nov 2025 - {end}; 5-minute buckets of the UTC day, timestamps as stored (UTC)"
           + ("; log scale" if log_y else ""))
    if by_season:
        legends = [([Line2D([0], [0], color=BLUE, lw=1.6, label="UK summer time days (fix at 15:00 UTC, vertical line)"),
                     Line2D([0], [0], color=ORANGE, lw=1.6, label="UK winter time days (fix at 16:00 UTC, vertical line)")], 2),
                   (_session_handles(), 3)]
        notes = ()
    else:
        legends = [(_session_handles(), 3)]
        notes = ["Vertical lines: WM/R 4 pm London fix, 15:00 UTC in UK summer time (29 Mar - 25 Oct 2026) and 16:00 UTC "
                 "otherwise; both drawn, all weekdays pooled."]
    top = _header(fig, title, sub, notes=notes, legends=legends)
    fig.supxlabel("UTC time of day (hour)", fontsize=9, color=INK2)
    fig.supylabel(ylabel, fontsize=9, color=INK2)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, top))
    fig.savefig(path)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------------------------------------------------
# report

def tidy(df):
    """Float columns holding only whole numbers (counts that went float because of a NaN elsewhere) become Int64."""
    out = df.copy()
    for c in out.columns:
        s = out[c]
        if s.dtype.kind == "f":
            v = s.dropna()
            if len(v) and np.isfinite(v).all() and (v == v.round()).all() and v.abs().max() < 2 ** 53:
                out[c] = s.round().astype("Int64")
    return out


def write_csv(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    tidy(df).to_csv(path, index=False, float_format="%.6g")
    print(f"wrote {path.parent.name}/{name} ({len(df)} rows)", flush=True)


def report(log=print):
    OUT.mkdir(parents=True, exist_ok=True)
    units, status = load_units()
    tri = load_tri()
    status["triangular_cache"] = ""
    for i, r in status.iterrows():
        if r["pair"] in CROSSES:
            status.loc[i, "triangular_cache"] = "ok" if (r["pair"], r["period"]) in tri else "not_run_or_missing_legs"
    write_csv(status, "status.csv")
    if not units:
        log("no units: nothing to report")
        return
    data_end = data_end_of(units)
    log(f"data end (latest day with a Parquet file in the year period): {data_end}")
    cov, miss, daily = coverage_tables(units, data_end)
    write_csv(cov, "coverage.csv")
    write_csv(miss, "coverage_missing.csv")
    write_csv(daily, "daily_qc.csv")
    days = month_frame(units)
    res, crs, tpd = simple_tables(days)
    write_csv(res, "resolution.csv")
    write_csv(crs, "crossed.csv")
    write_csv(tpd, "ticks_per_day.csv")
    sp, top = spike_tables(units, days)
    write_csv(sp, "spikes.csv")
    write_csv(top, "spikes_top.csv")
    wk = weekend_table(units, data_end)
    write_csv(wk, "weekend_gaps.csv")
    write_csv(gap_table(units, data_end), "tick_gaps.csv")
    write_csv(sim_day_table(units, data_end), "sim_days.csv")
    roll = pd.concat([u["rollover"] for u in units.values() if len(u["rollover"])], ignore_index=True)
    prof = pd.concat([u["profile"] for u in units.values() if len(u["profile"])], ignore_index=True)
    write_csv(roll, "rollover.csv")
    write_csv(prof, "profiles.csv")
    if tri:
        write_csv(pd.concat([t["table"] for t in tri.values() if len(t["table"])], ignore_index=True), "triangular.csv")
        write_csv(pd.concat([t["daily"] for t in tri.values() if len(t["daily"])], ignore_index=True),
                  "triangular_daily.csv")
    else:
        log("triangular: no cross has been checked (no cross Parquet yet); triangular.csv not written")
    fig_rollover(roll, OUT / "fig_rollover.png", data_end)
    spread_label = "median half-spread (bp of mid), log scale"
    vol_label = "standard deviation of 5-minute returns (bp)"
    fig_profile(prof, "median_half_spread_bp", spread_label, "Median half-spread by 5-minute bucket of the UTC day",
                OUT / "fig_profile_spread.png", data_end, log_y=True)
    fig_profile(prof, "std_return_5min_bp", vol_label, "Standard deviation of 5-minute returns by bucket of the UTC day",
                OUT / "fig_profile_vol.png", data_end)
    fig_profile(prof, "median_half_spread_bp", spread_label, "Median half-spread by bucket of the UTC day, by UK season",
                OUT / "fig_profile_spread_by_season.png", data_end, by_season=True, log_y=True)
    fig_profile(prof, "std_return_5min_bp", vol_label, "Standard deviation of 5-minute returns by bucket, by UK season",
                OUT / "fig_profile_vol_by_season.png", data_end, by_season=True)
    log("figures written")


# ---------------------------------------------------------------------------------------------------------------------
# command line

def pin_and_lower_priority(cpu):
    """Optionally pin this process to one logical CPU (Windows) and run at idle priority (yields to other jobs)."""
    if os.name != "nt":
        return
    import ctypes
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    h = k.GetCurrentProcess()
    k.SetPriorityClass(ctypes.c_void_p(h), 0x0040)                          # IDLE_PRIORITY_CLASS
    if cpu is not None:
        k.SetProcessAffinityMask(ctypes.c_void_p(h), ctypes.c_size_t(1 << cpu))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["status", "units", "triangular", "determinism", "tzscan", "report", "all"])
    ap.add_argument("--pairs", default=",".join(PAIRS))
    ap.add_argument("--crosses", default=",".join(CROSSES))
    ap.add_argument("--periods", default=",".join(PERIODS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--pin", type=int, default=None, help="pin to this logical CPU (Windows)")
    a = ap.parse_args(argv)
    pin_and_lower_priority(a.pin)
    pairs, crosses, periods = a.pairs.split(","), a.crosses.split(","), a.periods.split(",")
    if a.cmd == "status":
        _, st = load_units()
        print(st.to_string(index=False))
    if a.cmd in ("units", "all"):
        for pair in pairs:
            for period in periods:
                run_unit(pair, period, force=a.force)
    if a.cmd in ("triangular", "all"):
        for cross in crosses:
            for period in periods:
                run_triangular(cross, period, force=a.force)
    if a.cmd in ("determinism", "all"):
        determinism()
    if a.cmd in ("tzscan", "all"):
        tz_scan()
    if a.cmd in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
