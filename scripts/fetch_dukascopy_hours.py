"""Fetch Dukascopy ticks for given UTC hours of given days, every USD pair, for cross-source checks of the stress
months (scripts/cross_source_check.py): the downloader's own polite fetch (g10desk/data/dukascopy.py: one request at
a time, 1.5-2 s apart, retries with backoff, the shared lock and manifest).

    python scripts/fetch_dukascopy_hours.py 8-10 2015-01-15 2016-10-06 2025-04-03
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
from g10desk.universe import USD_PAIRS                                  # noqa: E402


def main(hours, *days):
    h0, h1 = (int(x) for x in hours.split("-"))
    want = [(p, dk.hour_start(dt.date.fromisoformat(d), h)) for d in days for h in range(h0, h1 + 1) for p in USD_PAIRS]
    lock = dk.hold_lock(dk.RAW / "fetch.lock")
    todo = [(p, h) for p, h in want if not dk.is_done(p, h)]
    print(f"{len(todo)} of {len(want)} pair-hours to fetch", flush=True)
    with open(dk.RAW / "manifest.ndjson", "a") as manifest:
        for pair, h in todo:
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
            time.sleep(random.uniform(1.5, 2.0))
    lock.close()
    print("done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
