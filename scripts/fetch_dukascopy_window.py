"""Fetch Dukascopy top-of-book ticks (with sizes) for the desk's window, 07:00-21:00 UTC, of every weekday in a date
range, for the micro-price study (g10desk/microprice.py): the downloader's own polite fetch (g10desk/data/dukascopy.py:
one request at a time, 1.5-2 s apart, retries with backoff, the shared lock and manifest), restricted to those hours.

    python scripts/fetch_dukascopy_window.py EURUSD 2026-04-01 2026-06-30
"""
import datetime as dt
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk.data import dukascopy as dk                               # noqa: E402

H0, H1 = 7, 21


def main(pair, lo, hi):
    lo, hi = dt.date.fromisoformat(lo), dt.date.fromisoformat(hi)
    hours = [dk.hour_start(d, h) for d in dk.days_between(lo, hi) if d.weekday() < 5 for h in range(H0, H1)]
    lock = dk.hold_lock(dk.RAW / "fetch.lock")
    todo = [h for h in hours if not dk.is_done(pair, h)]
    print(f"{pair}: {len(todo)} of {len(hours)} hours to fetch", flush=True)
    with open(dk.RAW / "manifest.ndjson", "a") as manifest:
        for i, h in enumerate(todo, 1):
            entry = {"pair": pair, "hour": h.strftime("%Y-%m-%dT%H")}
            try:
                status, body, date, n = dk.fetch_url(dk.url_for(pair, h))
                dk.save(pair, h, status, body)
                entry.update(status=status, bytes=len(body), tries=n, date=date)
            except RuntimeError as e:
                entry.update(status="failed", error=str(e))
                print(entry, flush=True)
            manifest.write(json.dumps(entry) + "\n")
            manifest.flush()
            if i % 100 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}; last {entry['hour']}; server time {entry.get('date')}", flush=True)
            time.sleep(random.uniform(1.5, 2.0))
    lock.close()


if __name__ == "__main__":
    main(*sys.argv[1:4])
