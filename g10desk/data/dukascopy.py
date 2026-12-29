"""Dukascopy top-of-book ticks: download plan, polite resumable fetch, decode, Parquet.

Feed (free, no login): https://datafeed.dukascopy.com/datafeed/{PAIR}/{YYYY}/{MM-1:02d}/{DD:02d}/{HH:02d}h_ticks.bi5,
months zero-based, times UTC. Each file is LZMA-compressed and holds 20-byte big-endian records: milliseconds since the
hour (int32), ask and bid in integer points (int32), ask and bid volume in millions (float32). An hour without ticks
comes back as an empty body.

Raw files are kept as fetched under data/raw/dukascopy/{PAIR}/{YYYY}/{MM}/{DD}/{HH}h_ticks.bi5 (calendar months, one-
based); a 404 leaves an empty {HH}h_ticks.404 marker. Every fetch appends a line to manifest.ndjson with the server's
Date header (the PC clock is not trusted). Parquet: data/ticks/{PAIR}/{PAIR}_{YYYY-MM-DD}.parquet, one file per pair
and UTC day, columns ts_ms (int64, UTC), bid and ask (int32 points; see universe.point_scale), bid_vol and ask_vol
(float32, millions).

    python -m g10desk.data.dukascopy plan
    python -m g10desk.data.dukascopy fetch [--phases ABC] [--limit N]
    python -m g10desk.data.dukascopy probe 2026-10-28T13
    python -m g10desk.data.dukascopy convert [--pairs EURUSD,USDJPY] [--force]
    python -m g10desk.data.dukascopy status
"""
import argparse
import datetime as dt
import http.client
import json
import lzma
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from g10desk.universe import CROSSES, PAIRS, USD_PAIRS, point_scale

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "dukascopy"
TICKS = ROOT / "data" / "ticks"
URL = "https://datafeed.dukascopy.com/datafeed/{pair}/{y:04d}/{m0:02d}/{d:02d}/{h:02d}h_ticks.bi5"
HEADERS = {"User-Agent": "Mozilla/5.0 (research; tick download)"}
RETRY_CODES = (429, 500, 502, 503, 504)

YEAR = (dt.date(2025, 11, 1), dt.date(2026, 10, 31))
RECENT = (dt.date(2026, 8, 1), dt.date(2026, 10, 31))
STRESS = (
    [dt.date(2015, 1, 15),                        # SNB removes the EUR/CHF floor, 09:30 Zurich (08:30 UTC)
     dt.date(2016, 10, 6), dt.date(2016, 10, 7),  # GBP flash crash, about 23:07 UTC on 6 Oct
     dt.date(2024, 8, 4), dt.date(2024, 8, 5)]    # JPY carry unwind: the Sunday-evening open, then Monday
    + [dt.date(2025, 4, 2) + dt.timedelta(days=i) for i in range(8)]  # US tariff shock, 2-9 Apr 2025
)

REC = np.dtype([("ms", ">i4"), ("ask", ">i4"), ("bid", ">i4"), ("ask_vol", ">f4"), ("bid_vol", ">f4")])
SCHEMA = pa.schema([("ts_ms", pa.int64()), ("bid", pa.int32()), ("ask", pa.int32()),
                    ("bid_vol", pa.float32()), ("ask_vol", pa.float32())])
ENCODING = {"ts_ms": "DELTA_BINARY_PACKED", "bid": "DELTA_BINARY_PACKED", "ask": "DELTA_BINARY_PACKED",
            "bid_vol": "BYTE_STREAM_SPLIT", "ask_vol": "BYTE_STREAM_SPLIT"}


def trading_hours(day):
    """UTC hours of `day` inside the FX week (opens Sunday 21:00 or 22:00 UTC, closes Friday 21:00 or 22:00 UTC,
    depending on New York daylight saving), with at least an hour's margin at each end."""
    wd = day.weekday()
    if wd == 5:
        return range(0)
    if wd == 6:
        return range(20, 24)
    if wd == 4:
        return range(0, 23)
    return range(24)


def days_between(lo, hi):
    return [lo + dt.timedelta(days=i) for i in range((hi - lo).days + 1)]


def hour_start(day, h):
    return dt.datetime(day.year, day.month, day.day, h, tzinfo=dt.timezone.utc)


def plan():
    """[(phase, pair, hour)] in the agreed order: the USD pairs for the last three months, then their stress days (A);
    the USD pairs for the rest of the year (B); the crosses in the same order (C). Most recent day first; within a day,
    pair by pair."""
    recent = days_between(*RECENT)[::-1]
    rest = [d for d in days_between(*YEAR)[::-1] if d < RECENT[0]]
    out = []
    for phase, days, pairs in (("A", recent + STRESS, USD_PAIRS), ("B", rest, USD_PAIRS),
                               ("C", recent + STRESS + rest, CROSSES)):
        for d in days:
            for p in pairs:
                out.extend((phase, p, hour_start(d, h)) for h in trading_hours(d))
    return out


def url_for(pair, hour):
    return URL.format(pair=pair, y=hour.year, m0=hour.month - 1, d=hour.day, h=hour.hour)


def raw_path(pair, hour):
    return RAW / pair / f"{hour.year:04d}" / f"{hour.month:02d}" / f"{hour.day:02d}" / f"{hour.hour:02d}h_ticks.bi5"


def is_done(pair, hour):
    path = raw_path(pair, hour)
    return path.exists() or path.with_suffix(".404").exists()


def records(body):
    """The records of one hourly file; an empty body is an hour without ticks."""
    if not body:
        return np.empty(0, REC)
    data = lzma.decompress(body)
    if len(data) % REC.itemsize:
        raise ValueError(f"{len(data)} bytes is not a whole number of {REC.itemsize}-byte records")
    return np.frombuffer(data, REC)


def fetch_url(url, opener=urllib.request.urlopen, sleep=time.sleep, tries=8, base=4.0, cap=900.0,
              jitter=random.random, errors=None):
    """(status, body, server Date header, attempts). Retries 429 and 5xx, timeouts, resets and bodies that do not
    decode, with exponential backoff and jitter; a 404 is returned at once. RuntimeError after `tries` attempts.
    Each failed attempt's reason is appended to `errors` when a list is given."""
    last = None
    for k in range(tries):
        if last is not None and errors is not None:
            errors.append(last)
        try:
            with opener(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
                body, date = r.read(), r.headers.get("Date")
            records(body)
            return 200, body, date, k + 1
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, b"", e.headers.get("Date") if e.headers else None, k + 1
            if e.code not in RETRY_CODES:
                raise
            last = f"HTTP {e.code}"
        except (OSError, ValueError, lzma.LZMAError, http.client.HTTPException) as e:
            last = f"{type(e).__name__}: {e}"
        sleep(min(cap, base * 2 ** k) * (0.5 + jitter()))
    raise RuntimeError(f"gave up after {tries} tries ({last}): {url}")


def save(pair, hour, status, body):
    path = raw_path(pair, hour)
    path.parent.mkdir(parents=True, exist_ok=True)
    if status == 404:
        path.with_suffix(".404").touch()
        return
    tmp = path.with_suffix(".part")
    tmp.write_bytes(body)
    os.replace(tmp, path)


def hold_lock(path):
    """Hold an exclusive lock on `path` for the life of the process; exit if another fetch holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"another fetch holds {path}")
    (path.parent / "fetch.pid").write_text(str(os.getpid()))
    return f


def fetch(phases="ABC", limit=None, spacing=(1.5, 2.0), passes=3, log=print):
    """Fetch every planned hour not yet on disk, one request at a time, `spacing` seconds apart. Hours that fail every
    retry are logged and tried again on the next pass (and on the next run)."""
    lock = hold_lock(RAW / "fetch.lock")
    with open(RAW / "manifest.ndjson", "a") as manifest:
        for npass in range(passes):
            todo = [(p, h) for ph, p, h in plan() if ph in phases and not is_done(p, h)][:limit]
            if not todo:
                break
            log(f"pass {npass + 1}: {len(todo)} hours to fetch", flush=True)
            t0, retries, failed, date = time.monotonic(), 0, 0, None
            for i, (p, h) in enumerate(todo, 1):
                entry = {"pair": p, "hour": h.strftime("%Y-%m-%dT%H")}
                try:
                    status, body, date, n = fetch_url(url_for(p, h))
                    save(p, h, status, body)
                    entry.update(status=status, bytes=len(body), tries=n, date=date)
                    retries += n - 1
                except RuntimeError as e:
                    failed += 1
                    entry.update(status="failed", error=str(e))
                    log(entry, flush=True)
                manifest.write(json.dumps(entry) + "\n")
                manifest.flush()
                if i % 200 == 0 or i == len(todo):
                    rate = i / (time.monotonic() - t0) * 3600
                    log(f"{i}/{len(todo)} at {rate:.0f} hours an hour; {retries} retries, {failed} failed; "
                        f"last {p} {entry['hour']}; server time {date}", flush=True)
                time.sleep(random.uniform(*spacing))
    lock.close()


def day_table(pair, day):
    """All ticks of one pair and UTC day, or None while an expected hour is still missing."""
    ts, recs = [], []
    for h in trading_hours(day):
        hour = hour_start(day, h)
        path = raw_path(pair, hour)
        if path.exists():
            r = records(path.read_bytes())
            ts.append(int(hour.timestamp() * 1000) + r["ms"].astype(np.int64))
            recs.append(r)
        elif not path.with_suffix(".404").exists():
            return None
    r = np.concatenate(recs) if recs else np.empty(0, REC)
    return pa.table({"ts_ms": np.concatenate(ts) if ts else np.empty(0, np.int64),
                     "bid": r["bid"].astype(np.int32), "ask": r["ask"].astype(np.int32),
                     "bid_vol": r["bid_vol"].astype(np.float32), "ask_vol": r["ask_vol"].astype(np.float32)},
                    schema=SCHEMA)


def write_parquet(table, path, pair):
    """zstd Parquet, byte-identical for identical input (no timestamps in the file)."""
    table = table.replace_schema_metadata({"pair": pair, "point_scale": str(point_scale(pair)),
                                           "source": "datafeed.dukascopy.com"})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    pq.write_table(table, tmp, compression="zstd", compression_level=9, use_dictionary=False,
                   column_encoding=ENCODING)
    os.replace(tmp, path)


def parquet_path(pair, day):
    return TICKS / pair / f"{pair}_{day.isoformat()}.parquet"


def convert(pairs=PAIRS, force=False, log=print):
    days = sorted(set(days_between(*YEAR)) | set(STRESS))
    for p in pairs:
        written = incomplete = 0
        for d in days:
            if not trading_hours(d):
                continue
            path = parquet_path(p, d)
            if path.exists() and not force:
                continue
            table = day_table(p, d)
            if table is None:
                incomplete += 1
                continue
            write_parquet(table, path, p)
            written += 1
        log(f"{p}: {written} days written, {incomplete} incomplete", flush=True)


def load_day(pair, day):
    """(ts_ms, bid, ask) of one pair-day in price units."""
    t = pq.read_table(parquet_path(pair, day))
    s = point_scale(pair)
    return t["ts_ms"].to_numpy(), t["bid"].to_numpy() / s, t["ask"].to_numpy() / s


def probe(hour, log=print):
    """Fetch one hour for all sixteen pairs (kept in the raw store) and print levels and spreads."""
    for p in PAIRS:
        if not is_done(p, hour):
            status, body, date, n = fetch_url(url_for(p, hour))
            save(p, hour, status, body)
            time.sleep(random.uniform(1.5, 2.0))
        path = raw_path(p, hour)
        r = records(path.read_bytes()) if path.exists() else np.empty(0, REC)
        s = point_scale(p)
        if len(r):
            log(f"{p}: {len(r):6d} ticks  bid {np.median(r['bid']) / s:.5f}  ask {np.median(r['ask']) / s:.5f}  "
                f"median spread {np.median(r['ask'] - r['bid']):.0f} points  crossed {(r['ask'] < r['bid']).sum()}",
                flush=True)
        else:
            log(f"{p}: no ticks ({'404' if not path.exists() else 'empty'})", flush=True)


def window(specs, pairs=USD_PAIRS, log=print):
    """Fetch the UTC hours given as 'YYYY-MM-DD:H0-H1' specs, hour by hour across `pairs`, logging attempts and seconds
    per file."""
    with open(RAW / "manifest.ndjson", "a") as manifest:
        for spec in specs:
            day, hours = spec.split(":")
            h0, h1 = (int(x) for x in hours.split("-"))
            for h in range(h0, h1 + 1):
                for p in pairs:
                    hour = hour_start(dt.date.fromisoformat(day), h)
                    if is_done(p, hour):
                        continue
                    t0, entry = time.monotonic(), {"pair": p, "hour": hour.strftime("%Y-%m-%dT%H")}
                    errors = []
                    try:
                        # single stream; backoff capped at 30 s: the feed's refusals look random, not a ban window
                        status, body, date, n = fetch_url(url_for(p, hour), tries=30, base=3.0, cap=30.0,
                                                          errors=errors)
                        save(p, hour, status, body)
                        entry.update(status=status, bytes=len(body), tries=n, date=date)
                    except RuntimeError as e:
                        entry.update(status="failed", error=str(e))
                    entry["errors"] = sorted(set(x[:40] for x in errors))
                    entry["seconds"] = round(time.monotonic() - t0, 1)
                    manifest.write(json.dumps(entry) + "\n")
                    manifest.flush()
                    log(json.dumps(entry), flush=True)
                    time.sleep(random.uniform(1.5, 2.0))


def status(log=print):
    counts = {}
    for ph, p, h in plan():
        c = counts.setdefault(ph, [0, 0])
        c[0] += 1
        c[1] += is_done(p, h)
    for ph, (n, done) in sorted(counts.items()):
        log(f"phase {ph}: {done}/{n} hours on disk")
    size = sum(f.stat().st_size for f in RAW.rglob("*.bi5"))
    log(f"raw: {size / 1e9:.2f} GB")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m g10desk.data.dukascopy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    f = sub.add_parser("fetch")
    f.add_argument("--phases", default="ABC")
    f.add_argument("--limit", type=int)
    pr = sub.add_parser("probe")
    pr.add_argument("hour", help="UTC hour, e.g. 2026-10-28T13")
    c = sub.add_parser("convert")
    c.add_argument("--pairs", default=",".join(PAIRS))
    c.add_argument("--force", action="store_true")
    sub.add_parser("status")
    w = sub.add_parser("window")
    w.add_argument("specs", nargs="+", help="YYYY-MM-DD:H0-H1 (UTC hours, inclusive)")
    w.add_argument("--pairs", default=",".join(USD_PAIRS))
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        items = plan()
        for ph in "ABC":
            sel = [x for x in items if x[0] == ph]
            print(f"phase {ph}: {len(sel)} hours, {len({(p, h.date()) for _, p, h in sel})} pair-days")
        print(f"total: {len(items)} hours")
    elif a.cmd == "fetch":
        fetch(a.phases, a.limit)
    elif a.cmd == "probe":
        probe(dt.datetime.strptime(a.hour, "%Y-%m-%dT%H").replace(tzinfo=dt.timezone.utc))
    elif a.cmd == "convert":
        convert(a.pairs.split(","), a.force)
    elif a.cmd == "status":
        status()
    elif a.cmd == "window":
        window(a.specs, a.pairs.split(","))


if __name__ == "__main__":
    main()
