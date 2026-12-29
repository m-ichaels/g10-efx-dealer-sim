"""histdata.com tick quotes: one zip per pair and month, free, no login.

The download page for a pair-month carries a form token; posting it to get.php returns a zip holding one CSV of
`YYYYMMDD HHMMSSmmm,bid,ask,0` rows. histdata's stamps are UTC-5 or UTC-4, switching at weekends, but not on one
clock rule: in 2026 the switch to UTC-4 came on 29 March (the European date), in October 2016 the return to UTC-5 after
30 October (the US date). The offset is therefore measured per trading week from the data (week_offsets): the FX week
opens on Sunday and closes on Friday at 17:00 New York time, so the hours between that instant in UTC and histdata's
raw stamp of the week's first Sunday tick (or last Friday tick) is the week's offset, taken from EURUSD and checked
against USDJPY, and applied to every pair (one provider, one clock). Read this way, histdata equals Dukascopy to the
tick on 17 Jun 2026 (median difference 0.000 bp, correlation of 1-second returns 1.000); the fixed UTC-5 reading used
before 1 Nov 2026 evening was an hour late from 29 March. A UTC day straddles two month files at month ends;
conversion reads a pair's months in order and splits by UTC day. histdata carries no volumes.

Raw zips: data/raw/histdata/{PAIR}/{PAIR}_{YYYYMM}.zip (manifest.ndjson beside them).
Parquet: data/ticks_hd/{PAIR}/{PAIR}_{YYYY-MM-DD}.parquet with ts_ms (int64, UTC), bid and ask (int32 points).

    python -m g10desk.data.histdata fetch [--pairs ...] [--months 2025-11:2026-10,2015-01,...]
    python -m g10desk.data.histdata convert [--pairs ...]
"""
import argparse
import datetime as dt
import io
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
import zipfile
from http.cookiejar import CookieJar
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from g10desk.universe import CROSSES, PAIRS, USD_PAIRS, point_scale

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "histdata"
TICKS = ROOT / "data" / "ticks_hd"
PAGE = "https://www.histdata.com/download-free-forex-historical-data/?/ascii/tick-data-quotes/{pair}/{y}/{m}"
GET = "https://www.histdata.com/get.php"
YEAR = [(2025, m) for m in (11, 12)] + [(2026, m) for m in range(1, 11)]
STRESS = [(2015, 1), (2016, 10), (2024, 8), (2025, 4)]
NEW_YORK = "America/New_York"
OFFSETS = RAW / "week_offsets.json"
SCHEMA = pa.schema([("ts_ms", pa.int64()), ("bid", pa.int32()), ("ask", pa.int32())])


def plan():
    """(pair, year, month) in order: USD pairs over the year (latest first), crosses over the year, then the stress
    months for every pair."""
    year = YEAR[::-1]
    return ([(p, y, m) for y, m in year for p in USD_PAIRS] + [(p, y, m) for y, m in year for p in CROSSES]
            + [(p, y, m) for y, m in STRESS for p in PAIRS])


def zip_path(pair, y, m):
    return RAW / pair / f"{pair}_{y:04d}{m:02d}.zip"


def download(pair, y, m, tries=6):
    """The zip for one pair-month (bytes). Retries with capped backoff; raises RuntimeError when it never succeeds."""
    last = None
    for k in range(tries):
        try:
            opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
            opener.addheaders = [("User-Agent", "Mozilla/5.0 (research; tick download)")]
            page_url = PAGE.format(pair=pair.lower(), y=y, m=m)
            page = opener.open(page_url, timeout=60).read().decode("utf-8", "replace")
            tk = re.search(r'id="tk" value="([^"]+)"', page)
            if not tk:
                raise ValueError("no form token on the page")
            form = urllib.parse.urlencode({"tk": tk.group(1), "date": str(y), "datemonth": f"{y}{m:02d}",
                                           "platform": "ASCII", "timeframe": "T", "fxpair": pair}).encode()
            req = urllib.request.Request(GET, data=form, headers={"Referer": page_url})
            body = opener.open(req, timeout=600).read()
            if body[:2] != b"PK":
                raise ValueError(f"not a zip ({len(body)} bytes)")
            zipfile.ZipFile(io.BytesIO(body)).testzip()
            return body
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
            time.sleep(min(60.0, 5.0 * 2 ** k) * (0.5 + random.random()))
    raise RuntimeError(f"{pair} {y}-{m:02d}: {last}")


def fetch(items, spacing=(5.0, 8.0), log=print):
    RAW.mkdir(parents=True, exist_ok=True)
    with open(RAW / "manifest.ndjson", "a") as manifest:
        for pair, y, m in items:
            path = zip_path(pair, y, m)
            if path.exists():
                continue
            t0, entry = time.monotonic(), {"pair": pair, "month": f"{y:04d}-{m:02d}"}
            try:
                body = download(pair, y, m)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".part")
                tmp.write_bytes(body)
                os.replace(tmp, path)
                entry.update(status="ok", bytes=len(body))
            except RuntimeError as e:
                entry.update(status="failed", error=str(e))
            entry["seconds"] = round(time.monotonic() - t0, 1)
            manifest.write(json.dumps(entry) + "\n")
            manifest.flush()
            log(json.dumps(entry), flush=True)
            time.sleep(random.uniform(*spacing))


def _raw(path):
    z = zipfile.ZipFile(path)
    name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
    with z.open(name) as f:
        df = pd.read_csv(f, header=None, names=["stamp", "bid", "ask", "vol"], dtype={"stamp": str}, engine="c")
    return df, pd.to_datetime(df["stamp"], format="%Y%m%d %H%M%S%f")


def _week_key(local):
    """The Sunday that opens each row's trading week, as a datetime64[D] array."""
    day = local.dt.normalize()
    back = (local.dt.weekday.to_numpy() + 1) % 7
    return (day - pd.to_timedelta(back, unit="D")).to_numpy().astype("datetime64[D]")


def _ny_17_utc_hour(date):
    import zoneinfo
    t = dt.datetime(date.year, date.month, date.day, 17, tzinfo=zoneinfo.ZoneInfo(NEW_YORK))
    return t.astimezone(dt.timezone.utc).hour


def offsets_from(local):
    """{week Sunday: offset hours} from one file's raw stamps: Sunday's first tick against 17:00 New York, else
    Friday's last tick against the close."""
    week = _week_key(local)
    wd = local.dt.weekday.to_numpy()
    out = {}
    for w in np.unique(week):
        sel = week == w
        sunday = dt.date.fromisoformat(str(w))
        sun = local[sel & (wd == 6)]
        fri = local[sel & (wd == 4)]
        if len(sun):
            out[sunday.isoformat()] = _ny_17_utc_hour(sunday) - int(sun.iloc[0].hour)
        elif len(fri):
            friday = sunday + dt.timedelta(days=5)
            out[sunday.isoformat()] = _ny_17_utc_hour(friday) - (int(fri.iloc[-1].hour) + 1)
    return out


def week_offsets(rebuild=False, log=print):
    """{week Sunday ISO: hours to add} for every downloaded week, from EURUSD's files, checked against USDJPY's."""
    if OFFSETS.exists() and not rebuild:
        return json.loads(OFFSETS.read_text())
    table, check = {}, {}
    for pair, target in (("EURUSD", table), ("USDJPY", check)):
        for _, y, m in sorted({(p, y, m) for p, y, m in plan() if p == pair}):
            path = zip_path(pair, y, m)
            if path.exists():
                for w, off in offsets_from(_raw(path)[1]).items():
                    target.setdefault(w, off)
    bad = {w: o for w, o in table.items() if o not in (4, 5)}
    clash = {w: (o, check[w]) for w, o in table.items() if w in check and check[w] != o}
    if bad or clash:
        raise ValueError(f"week offsets outside 4-5 h: {bad}; EURUSD and USDJPY disagree: {clash}")
    OFFSETS.write_text(json.dumps(dict(sorted(table.items())), indent=0))
    log(f"{len(table)} weeks: offset 5 h in {sum(v == 5 for v in table.values())}, "
        f"4 h in {sum(v == 4 for v in table.values())}", flush=True)
    return table


def read_month(path, pair, offsets=None):
    """(ts_ms UTC, bid points, ask points) of one month zip, each trading week shifted by its measured offset."""
    offsets = week_offsets() if offsets is None else offsets
    df, local = _raw(path)
    week = _week_key(local).astype(str)
    hours = pd.Series(week).map(offsets)
    if hours.isna().any():
        missing = sorted(set(week[hours.isna().to_numpy()]))
        raise KeyError(f"no measured offset for weeks {missing[:5]} in {path.name}")
    t = local + pd.to_timedelta(hours.to_numpy(), unit="h")
    ts = t.to_numpy().astype("datetime64[ms]").astype(np.int64)
    s = point_scale(pair)
    return ts, np.rint(df["bid"].to_numpy() * s).astype(np.int32), np.rint(df["ask"].to_numpy() * s).astype(np.int32)


def parquet_path(pair, day):
    return TICKS / pair / f"{pair}_{day.isoformat()}.parquet"


def _next_month(y, m):
    return (y + 1, 1) if m == 12 else (y, m + 1)


def _day_index(day):
    return (day - dt.date(1970, 1, 1)).days


def write_day(pair, day, ts, bid, ask):
    order = np.argsort(ts, kind="stable")
    table = pa.table({"ts_ms": ts[order], "bid": bid[order], "ask": ask[order]}, schema=SCHEMA)
    table = table.replace_schema_metadata({"pair": pair, "point_scale": str(point_scale(pair)),
                                           "source": "histdata.com (New York local time to UTC)"})
    path = parquet_path(pair, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    pq.write_table(table, tmp, compression="zstd", compression_level=9, use_dictionary=False,
                   column_encoding={"ts_ms": "DELTA_BINARY_PACKED", "bid": "DELTA_BINARY_PACKED",
                                    "ask": "DELTA_BINARY_PACKED"})
    os.replace(tmp, path)


def convert(pairs=PAIRS, log=print):
    """Every complete UTC day of each pair's downloaded months to zstd Parquet.

    Month file (y, m) covers 05:00 UTC on the 1st to 05:00 UTC on the 1st of the next month. A UTC day other than a
    1st lies inside one file; the 1st takes 00:00-05:00 from the previous month's file (carried forward) and the rest
    from its own, and is written only when both are present.
    """
    for pair in pairs:
        months = sorted({(y, m) for p, y, m in plan() if p == pair and zip_path(p, y, m).exists()})
        written, carry = 0, None
        for y, m in months:
            ts, bid, ask = read_month(zip_path(pair, y, m), pair)
            days = ts // 86_400_000
            first_this = _day_index(dt.date(y, m, 1))
            first_next = _day_index(dt.date(*_next_month(y, m), 1))
            for d in np.unique(days[days < first_next]):
                sel = days == d
                t_d, b_d, a_d = ts[sel], bid[sel], ask[sel]
                if d == first_this:
                    if carry is None or carry[0] != d:
                        continue                                   # the previous month is not downloaded
                    t_d, b_d, a_d = (np.concatenate([carry[1], t_d]), np.concatenate([carry[2], b_d]),
                                     np.concatenate([carry[3], a_d]))
                day = dt.date(1970, 1, 1) + dt.timedelta(days=int(d))
                if not parquet_path(pair, day).exists():
                    write_day(pair, day, t_d, b_d, a_d)
                    written += 1
            spill = days == first_next
            carry = (first_next, ts[spill], bid[spill], ask[spill])
        log(f"{pair}: {written} days written from {len(months)} months", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m g10desk.data.histdata")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--pairs", default=",".join(PAIRS))
    f.add_argument("--only", default="", help="comma-separated YYYY-MM to restrict to")
    c = sub.add_parser("convert")
    c.add_argument("--pairs", default=",".join(PAIRS))
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        pairs = set(a.pairs.split(","))
        only = {tuple(int(x) for x in s.split("-")) for s in a.only.split(",") if s}
        fetch([(p, y, m) for p, y, m in plan() if p in pairs and (not only or (y, m) in only)])
    else:
        convert(a.pairs.split(","))


if __name__ == "__main__":
    main()
