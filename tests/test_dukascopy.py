import datetime as dt
import hashlib
import lzma
import urllib.error

import numpy as np
import pyarrow.parquet as pq
import pytest

from g10desk import universe
from g10desk.data import dukascopy as dk

URL = "https://example.invalid/EURUSD/2026/09/28/13h_ticks.bi5"


def bi5(rows):
    return lzma.compress(np.array(rows, dtype=dk.REC).tobytes(), format=lzma.FORMAT_ALONE)


class Response:
    def __init__(self, body):
        self.body, self.headers = body, {"Date": "Sun, 01 Nov 2026 15:00:00 GMT"}

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def scripted_opener(script):
    """An opener that answers call k with script[k]: an int is an HTTP error code, an exception is raised."""
    calls = []

    def opener(req, timeout):
        calls.append(req.full_url)
        item = script[len(calls) - 1]
        if isinstance(item, int):
            raise urllib.error.HTTPError(req.full_url, item, "error", {"Date": "d"}, None)
        if isinstance(item, Exception):
            raise item
        return Response(item)

    return opener, calls


def test_url_months_are_zero_based():
    hour = dt.datetime(2026, 1, 5, 7, tzinfo=dt.timezone.utc)
    assert dk.url_for("EURUSD", hour) == "https://datafeed.dukascopy.com/datafeed/EURUSD/2026/00/05/07h_ticks.bi5"


def test_trading_hours():
    assert list(dk.trading_hours(dt.date(2026, 10, 31))) == []                # Saturday
    assert list(dk.trading_hours(dt.date(2026, 11, 1))) == [20, 21, 22, 23]   # Sunday
    assert list(dk.trading_hours(dt.date(2026, 10, 30))) == list(range(23))   # Friday
    assert list(dk.trading_hours(dt.date(2026, 10, 28))) == list(range(24))


def test_records_decode():
    r = dk.records(bi5([(0, 108125, 108120, 1.5, 2.25), (3_599_999, 108130, 108126, 0.5, 1.0)]))
    assert r["ms"].tolist() == [0, 3_599_999]
    assert r["ask"].tolist() == [108125, 108130]
    assert r["bid"].tolist() == [108120, 108126]
    assert r["ask_vol"].tolist() == [1.5, 0.5]
    assert r["bid_vol"].tolist() == [2.25, 1.0]
    assert len(dk.records(b"")) == 0
    with pytest.raises(ValueError):
        dk.records(lzma.compress(b"x" * 21, format=lzma.FORMAT_ALONE))


def test_fetch_backs_off_on_rate_limits_timeouts_and_bad_bodies():
    body = bi5([(5, 2, 1, 1.0, 1.0)])
    opener, calls = scripted_opener([503, TimeoutError("timed out"), b"\x00not lzma", body])
    sleeps = []
    status, got, date, attempts = dk.fetch_url(URL, opener=opener, sleep=sleeps.append, jitter=lambda: 0.5)
    assert (status, got, attempts, len(calls)) == (200, body, 4, 4)
    assert sleeps == [4.0, 8.0, 16.0]
    assert date == "Sun, 01 Nov 2026 15:00:00 GMT"


def test_fetch_returns_404_without_retrying():
    opener, calls = scripted_opener([404])
    status, body, _, attempts = dk.fetch_url(URL, opener=opener, sleep=lambda s: None)
    assert (status, body, attempts, len(calls)) == (404, b"", 1, 1)


def test_fetch_gives_up_and_does_not_retry_other_errors():
    opener, _ = scripted_opener([503, 503, 503])
    with pytest.raises(RuntimeError):
        dk.fetch_url(URL, opener=opener, sleep=lambda s: None, tries=3)
    opener, calls = scripted_opener([403])
    with pytest.raises(urllib.error.HTTPError):
        dk.fetch_url(URL, opener=opener, sleep=lambda s: None)
    assert len(calls) == 1


def test_plan_order_and_coverage():
    items = dk.plan()
    assert len(items) == len({(p, h) for _, p, h in items})
    assert [ph for ph, _, _ in items] == sorted(ph for ph, _, _ in items)
    assert {p for ph, p, _ in items if ph in "AB"} == set(universe.USD_PAIRS)
    assert {p for ph, p, _ in items if ph == "C"} == set(universe.CROSSES)
    assert items[0] == ("A", "EURUSD", dt.datetime(2026, 10, 30, 0, tzinfo=dt.timezone.utc))
    assert all(h.weekday() != 5 for _, _, h in items)
    hours = {p: frozenset(h for _, q, h in items if q == p) for p in universe.PAIRS}
    assert len(set(hours.values())) == 1
    a = {h.date() for ph, _, h in items if ph == "A"}
    assert a == {d for d in dk.days_between(*dk.RECENT) + dk.STRESS if dk.trading_hours(d)}


def test_parquet_from_raw_is_byte_identical(tmp_path, monkeypatch):
    monkeypatch.setattr(dk, "RAW", tmp_path / "raw")
    day = dt.date(2026, 10, 28)
    rng = np.random.default_rng(0)
    for h in dk.trading_hours(day):
        hour = dk.hour_start(day, h)
        if h == 3:
            dk.save("USDJPY", hour, 404, b"")
            continue
        ms = np.sort(rng.integers(0, 3_600_000, 50))
        bid = 150_000 + rng.integers(-50, 50, 50)
        dk.save("USDJPY", hour, 200, bi5([(int(m), int(b) + 3, int(b), 1.0, 2.0) for m, b in zip(ms, bid)]))
    t = dk.day_table("USDJPY", day)
    assert t.num_rows == 23 * 50
    ts = t["ts_ms"].to_numpy()
    assert ts[0] >= dk.hour_start(day, 0).timestamp() * 1000 and np.all(np.diff(ts) >= 0)
    assert np.all(t["ask"].to_numpy() - t["bid"].to_numpy() == 3)
    p1, p2 = tmp_path / "a.parquet", tmp_path / "b.parquet"
    dk.write_parquet(t, p1, "USDJPY")
    dk.write_parquet(dk.day_table("USDJPY", day), p2, "USDJPY")
    assert hashlib.sha256(p1.read_bytes()).digest() == hashlib.sha256(p2.read_bytes()).digest()
    back = pq.read_table(p1)
    assert back["bid"].to_pylist() == t["bid"].to_pylist()
    assert back.schema.metadata[b"point_scale"] == b"1000"
    dk.raw_path("USDJPY", dk.hour_start(day, 5)).unlink()
    assert dk.day_table("USDJPY", day) is None


def test_cross_legs():
    assert universe.legs("EURGBP") == (("EURUSD", 1), ("GBPUSD", -1))
    assert universe.legs("EURJPY") == (("EURUSD", 1), ("USDJPY", 1))
    assert universe.legs("EURCHF") == (("EURUSD", 1), ("USDCHF", 1))
    assert universe.legs("AUDJPY") == (("AUDUSD", 1), ("USDJPY", 1))
    usd = {"EUR": 1.10, "GBP": 1.30, "JPY": 1 / 150, "CHF": 1 / 0.80, "NOK": 1 / 10.5, "SEK": 1 / 9.5, "AUD": 0.65}
    px = {p: usd.get(universe.base(p), 1.0) / usd.get(universe.quote(p), 1.0) for p in universe.PAIRS
          if universe.base(p) in usd | {"USD": 1} and universe.quote(p) in usd | {"USD": 1}}
    for c in universe.CROSSES:
        (p1, e1), (p2, e2) = universe.legs(c)
        assert px[p1] ** e1 * px[p2] ** e2 == pytest.approx(px[c], rel=1e-12)
    assert universe.point_scale("EURJPY") == 1_000
    assert universe.point_scale("USDNOK") == 100_000
