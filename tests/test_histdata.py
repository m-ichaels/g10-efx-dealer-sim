import datetime as dt
import io
import zipfile

import numpy as np
import pyarrow.parquet as pq
import pytest

from g10desk.data import histdata as hd


OFFSETS = {"2026-03-01": 5, "2026-03-29": 4, "2026-04-05": 4, "2026-06-14": 4, "2026-10-18": 4, "2026-01-11": 5}


@pytest.fixture(autouse=True)
def fixed_offsets(monkeypatch):
    """The week offsets measured from the real files for the weeks these cases use (no download needed)."""
    monkeypatch.setattr(hd, "week_offsets", lambda *a, **k: OFFSETS)


def month_zip(path, rows):
    """A histdata-style zip: one CSV of 'YYYYMMDD HHMMSSmmm,bid,ask,0' rows on histdata's raw clock."""
    buf = io.StringIO()
    for stamp, bid, ask in rows:
        buf.write(f"{stamp},{bid:.6f},{ask:.6f},0\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("DAT_ASCII_EURUSD_T_X.csv", buf.getvalue())


def test_read_month_converts_est_to_utc_and_scales_to_points(tmp_path):
    p = tmp_path / "m.zip"
    month_zip(p, [("20260302 093015250", 1.084210, 1.084230), ("20260302 190000000", 1.08, 1.0801)])
    ts, bid, ask = hd.read_month(p, "EURUSD")
    t0 = dt.datetime(2026, 3, 2, 14, 30, 15, 250_000, tzinfo=dt.timezone.utc)   # 09:30 EST is 14:30 UTC
    assert ts[0] == int(t0.timestamp() * 1000)
    assert bid.tolist() == [108421, 108000] and ask.tolist() == [108423, 108010]
    ts_j, bid_j, _ = hd.read_month(p, "USDJPY")
    assert bid_j[0] == 1084                                                         # JPY pairs: 1e3 points


def test_read_month_uses_new_york_daylight_saving(tmp_path):
    p = tmp_path / "m.zip"
    month_zip(p, [("20260617 080000000", 1.1, 1.1001), ("20261023 165959000", 1.1, 1.1001),
                  ("20260115 080000000", 1.1, 1.1001)])
    ts, _, _ = hd.read_month(p, "EURUSD")
    expect = [dt.datetime(2026, 6, 17, 12, tzinfo=dt.timezone.utc),                # EDT: UTC-4
              dt.datetime(2026, 10, 23, 20, 59, 59, tzinfo=dt.timezone.utc),        # Friday close, 17:00 New York
              dt.datetime(2026, 1, 15, 13, tzinfo=dt.timezone.utc)]                 # EST: UTC-5
    assert ts.tolist() == [int(x.timestamp() * 1000) for x in expect]


def test_convert_joins_the_first_of_the_month_across_two_files(tmp_path, monkeypatch):
    monkeypatch.setattr(hd, "RAW", tmp_path / "raw")
    monkeypatch.setattr(hd, "TICKS", tmp_path / "ticks")
    monkeypatch.setattr(hd, "YEAR", [(2026, 3), (2026, 4)])
    monkeypatch.setattr(hd, "STRESS", [])
    # March file: 31 Mar 12:00 New York (16:00 UTC, daylight saving) and 21:00 (01:00 UTC on 1 April: spills over)
    month_zip(hd.zip_path("EURUSD", 2026, 3), [("20260331 120000000", 1.1, 1.1001),
                                                ("20260331 210000000", 1.2, 1.2001)])
    # April file: 1 Apr 06:00 EST (11:00 UTC)
    month_zip(hd.zip_path("EURUSD", 2026, 4), [("20260401 060000000", 1.3, 1.3001)])
    hd.convert(["EURUSD"], log=lambda *a, **k: None)
    mar31 = pq.read_table(hd.parquet_path("EURUSD", dt.date(2026, 3, 31)))
    apr1 = pq.read_table(hd.parquet_path("EURUSD", dt.date(2026, 4, 1)))
    assert mar31["bid"].to_pylist() == [110000]
    assert apr1["bid"].to_pylist() == [120000, 130000]                              # carried rows first, in time order
    assert apr1.schema.metadata[b"point_scale"] == b"100000"


def test_first_of_month_is_not_written_without_the_previous_file(tmp_path, monkeypatch):
    monkeypatch.setattr(hd, "RAW", tmp_path / "raw")
    monkeypatch.setattr(hd, "TICKS", tmp_path / "ticks")
    monkeypatch.setattr(hd, "YEAR", [(2026, 4)])
    monkeypatch.setattr(hd, "STRESS", [])
    month_zip(hd.zip_path("EURUSD", 2026, 4), [("20260401 060000000", 1.3, 1.3001),
                                                ("20260402 060000000", 1.31, 1.3101)])
    hd.convert(["EURUSD"], log=lambda *a, **k: None)
    assert not hd.parquet_path("EURUSD", dt.date(2026, 4, 1)).exists()
    assert hd.parquet_path("EURUSD", dt.date(2026, 4, 2)).exists()


def test_plan_covers_every_pair_month_once():
    items = hd.plan()
    assert len(items) == len(set(items)) == 16 * (len(hd.YEAR) + len(hd.STRESS))


def test_offsets_from_raw_stamps_use_the_sunday_open_and_the_friday_close():
    import pandas as pd
    local = pd.Series(pd.to_datetime(["2026-03-08 16:00:10", "2026-03-09 10:00:00",      # week of 8 Mar: open 16:00
                                      "2026-03-31 09:00:00", "2026-04-03 16:59:58",      # week of 29 Mar: close only
                                      "2026-01-11 17:00:03"]))                           # week of 11 Jan: open 17:00
    off = hd.offsets_from(local)
    assert off == {"2026-03-08": 5, "2026-03-29": 4, "2026-01-11": 5}
