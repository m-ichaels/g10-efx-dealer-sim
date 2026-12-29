"""Synthetic cases for the M0 QC functions: spike detector, expected-hours rule, triangular gap."""
import datetime as dt
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from g10desk.universe import legs

_spec = importlib.util.spec_from_file_location("m0_qc", Path(__file__).resolve().parents[1] / "scripts" / "m0_qc.py")
qc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qc)

N, T = 7200, 3000
DELTA = 6e-4                                                   # 6 bp, 30 times the 0.2 bp one-second noise


def walk(n=N, sigma_bp=0.2, seed=1):
    rng = np.random.default_rng(seed)
    return 100_000.0 * np.cumprod(1 + rng.normal(0, sigma_bp, n) * 1e-4)


def spikes_of(x, **kw):
    return qc.detect_spikes(x, **kw)


# ---------------------------------------------------------------------------------------------------------------------
# spike detector

def test_noise_alone_gives_no_spikes():
    assert len(spikes_of(walk())["t"]) == 0


def test_one_second_spike_up_that_reverts_fully_is_found_once():
    x = walk()
    x[T] *= 1 + DELTA                                          # up at T, back at T + 1
    s = spikes_of(x)
    assert s["t"].tolist() == [T]
    assert s["direction"].tolist() == [1]
    assert s["size_bp"][0] == pytest.approx(6.0, abs=1.0)
    assert s["reverted"][0] == pytest.approx(1.0, abs=0.1)
    assert s["nsigma"][0] > 10


def test_spike_down_has_negative_direction():
    x = walk()
    x[T] *= 1 - DELTA
    s = spikes_of(x)
    assert s["t"].tolist() == [T] and s["direction"].tolist() == [-1]


def test_a_jump_that_stays_is_not_a_spike():
    x = walk()
    x[T:] *= 1 + DELTA
    assert len(spikes_of(x)["t"]) == 0


def test_reversion_must_reach_half_within_two_seconds():
    base = walk()
    for share, found in ((0.7, True), (0.3, False)):           # share of the jump given back at T + 1 and kept
        x = base.copy()
        x[T] *= 1 + DELTA
        x[T + 1:] *= 1 + DELTA * (1 - share)
        assert (len(spikes_of(x)["t"]) == 1) is found, share
    x = base.copy()                                            # back only at T + 2: still within two seconds
    x[T:T + 2] *= 1 + DELTA
    assert spikes_of(x)["t"].tolist() == [T]
    x = base.copy()                                            # back at T + 3: too late
    x[T:T + 3] *= 1 + DELTA
    assert len(spikes_of(x)["t"]) == 0


def test_move_below_ten_sigma_is_not_flagged():
    x = walk()
    x[T] *= 1 + 1.2e-4                                         # about 6 sigma
    assert len(spikes_of(x)["t"]) == 0


def test_two_spikes_twenty_seconds_apart_are_both_found():
    x = walk()
    x[T] *= 1 + DELTA
    x[T + 20] *= 1 - DELTA
    assert spikes_of(x)["t"].tolist() == [T, T + 20]


def test_the_threshold_uses_the_surrounding_hour_not_the_whole_series():
    quiet, loud = walk(sigma_bp=0.05), walk(sigma_bp=2.0, seed=2)
    x = np.concatenate([quiet, loud * quiet[-1] / loud[0]])        # same 6 bp bump: 120 sigma in the first hour only
    a, b = T, N + T
    x[a] *= 1 + DELTA
    x[b] *= 1 + DELTA
    assert spikes_of(x)["t"].tolist() == [a]


def test_flat_series_with_one_reverting_bump_counts_and_constant_series_does_not():
    x = np.full(1000, 100_000.0)
    assert len(spikes_of(x)["t"]) == 0
    x[500] = 100_010.0
    s = spikes_of(x)
    assert s["t"].tolist() == [500] and np.isinf(s["nsigma"][0]) and s["sigma_bp"][0] == 0.0


def test_series_too_short_or_ending_right_after_a_jump_is_handled():
    assert len(spikes_of(np.array([1.0, 1.1, 1.0]))["t"]) == 0
    x = walk(n=500)
    x[-2] *= 1 + DELTA                                         # one second left to revert: it does (the last point)
    assert spikes_of(x)["t"].tolist() == [498]
    x = walk(n=500)
    x[-1] *= 1 + DELTA                                         # nothing after the jump: cannot be shown to revert
    assert len(spikes_of(x)["t"]) == 0


def test_spikes_match_a_direct_loop_on_a_short_series():
    x = walk(n=400)
    x[200] *= 1 + DELTA
    r = np.diff(x) / x[:-1] * 1e4
    found = []
    for j in range(len(r)):
        lo, hi = max(0, j - qc.SPIKE_HALF_WINDOW), min(len(r) - 1, j + qc.SPIKE_HALF_WINDOW)
        keep = [i for i in range(lo, hi + 1) if abs(i - j) > qc.SPIKE_EXCLUDE]
        sd = np.std(r[keep], ddof=1)
        t = j + 1
        if abs(r[j]) > 10 * sd and any(t + k < len(x) and (x[t] - x[t + k]) / (x[t] - x[t - 1]) >= 0.5
                                       for k in (1, 2)):
            found.append(t)
    assert found == [200]
    assert spikes_of(x)["t"].tolist() == found


# ---------------------------------------------------------------------------------------------------------------------
# calendar and the expected-hours rule

def hours(day):
    return np.nonzero(qc.expected_hours_of_day(day))[0].tolist()


def test_monday_to_thursday_have_all_24_hours_and_saturday_none():
    for d in (dt.date(2026, 6, 15), dt.date(2026, 6, 16), dt.date(2026, 6, 17), dt.date(2026, 6, 18)):
        assert hours(d) == list(range(24))
    assert hours(dt.date(2026, 6, 20)) == []


def test_friday_runs_to_20_59_utc():
    assert hours(dt.date(2026, 6, 19)) == list(range(21))
    assert hours(dt.date(2026, 1, 16)) == list(range(21))               # also in winter


def test_sunday_opens_at_22_utc_in_winter_and_21_utc_in_us_daylight_saving():
    assert hours(dt.date(2026, 1, 11)) == [22, 23]
    assert hours(dt.date(2026, 6, 14)) == [21, 22, 23]
    assert not qc.expected_hour(dt.date(2026, 6, 14), 20) and qc.expected_hour(dt.date(2026, 6, 14), 21)
    assert not qc.expected_hour(dt.date(2026, 1, 11), 21) and qc.expected_hour(dt.date(2026, 1, 11), 22)


def test_us_daylight_saving_boundaries():
    assert qc.nth_sunday(2026, 3, 2) == dt.date(2026, 3, 8) and qc.nth_sunday(2026, 11, 1) == dt.date(2026, 11, 1)
    assert qc.nth_sunday(2025, 11, 1) == dt.date(2025, 11, 2) and qc.nth_sunday(2026, 3, -1) == dt.date(2026, 3, 29)
    assert qc.nth_sunday(2026, 10, -1) == dt.date(2026, 10, 25)
    assert not qc.us_dst(dt.date(2026, 3, 1)) and hours(dt.date(2026, 3, 1)) == [22, 23]
    assert qc.us_dst(dt.date(2026, 3, 8)) and hours(dt.date(2026, 3, 8)) == [21, 22, 23]     # second Sunday of March
    assert qc.us_dst(dt.date(2026, 10, 25)) and hours(dt.date(2026, 10, 25)) == [21, 22, 23]
    assert not qc.us_dst(dt.date(2026, 11, 1)) and hours(dt.date(2026, 11, 1)) == [22, 23]   # first Sunday of November
    assert not qc.us_dst(dt.date(2025, 11, 2)) and hours(dt.date(2025, 11, 2)) == [22, 23]   # first Sunday of the data


def test_uk_summer_time_boundaries():
    assert not qc.uk_summer(dt.date(2026, 3, 28)) and qc.uk_summer(dt.date(2026, 3, 29))
    assert qc.uk_summer(dt.date(2026, 10, 24)) and not qc.uk_summer(dt.date(2026, 10, 25))
    assert not qc.uk_summer(dt.date(2026, 1, 15)) and qc.uk_summer(dt.date(2026, 6, 17))


def test_expected_hours_in_a_full_week_and_the_matrix():
    week = [dt.date(2026, 6, 14) + dt.timedelta(days=i) for i in range(7)]          # Sunday to Saturday
    m = qc.expected_matrix(week)
    assert m.shape == (7, 24)
    assert m.sum(axis=1).tolist() == [3, 24, 24, 24, 24, 21, 0]
    assert qc.expected_matrix([]).shape == (0, 24)


def test_period_ranges():
    assert qc.period_range("year") == (dt.date(2025, 11, 1), dt.date(2026, 10, 31))
    assert qc.period_range("year", dt.date(2026, 10, 23))[1] == dt.date(2026, 10, 23)
    assert qc.period_range("2024-08") == (dt.date(2024, 8, 1), dt.date(2024, 8, 31))


# ---------------------------------------------------------------------------------------------------------------------
# triangular gap

def test_triangular_gap_is_zero_when_the_cross_is_the_product_of_its_legs():
    eurusd, usdjpy, gbpusd, usdnok = 1.1000, 150.0, 1.3000, 10.5
    for cross, value in (("EURJPY", eurusd * usdjpy), ("EURGBP", eurusd / gbpusd), ("GBPJPY", gbpusd * usdjpy),
                         ("EURNOK", eurusd * usdnok)):
        (p1, e1), (p2, e2) = legs(cross)
        mids = {"EURUSD": eurusd, "USDJPY": usdjpy, "GBPUSD": gbpusd, "USDNOK": usdnok}
        g = qc.triangular_gap(np.array([value]), (np.array([mids[p1]]), np.array([mids[p2]])), (e1, e2))
        assert g[0] == pytest.approx(0.0, abs=1e-9), cross


def test_triangular_gap_sign_and_size_in_bp():
    (p1, e1), (p2, e2) = legs("EURGBP")                        # EURUSD * GBPUSD ** -1
    assert (p1, e1, p2, e2) == ("EURUSD", 1, "GBPUSD", -1)
    eurusd, gbpusd = np.full(3, 1.10), np.full(3, 1.30)
    implied = 1.10 / 1.30
    cross = implied * np.array([1 + 2e-4, 1.0, 1 - 5e-4])
    g = qc.triangular_gap(cross, (eurusd, gbpusd), (e1, e2))
    assert g == pytest.approx([2.0, 0.0, -5.0], abs=1e-6)       # bp, signed: cross above or below the legs


def test_gap_stats_percentiles_and_share_above_half_the_quoted_spread():
    gap = np.concatenate([np.zeros(98), [5.0, -5.0]])
    spread = np.full(100, 4.0)                                 # quoted spread 4 bp, so the threshold is 2 bp
    st = qc.gap_stats(gap, spread)
    assert st["n_seconds"] == 100 and st["threshold_bp"] == 2.0 and st["median_quoted_spread_bp"] == 4.0
    assert st["gap_median_bp"] == 0.0 and st["share_abs_gap_above_threshold"] == pytest.approx(0.02)
    assert st["gap_p99_bp"] == pytest.approx(np.percentile(gap, 99)) and st["gap_p01_bp"] == pytest.approx(-0.05)
    assert qc.gap_stats([], [])["n_seconds"] == 0


def test_second_grid_carries_the_last_quote_forward():
    ts = np.array([1_000, 2_500, 5_000, 5_900])
    bid, ask = np.array([10.0, 11.0, 12.0, 13.0]), np.array([10.5, 11.5, 12.5, 13.5])
    s0, mid, hs = qc.second_grid(ts, bid, ask)
    assert s0 == 1 and len(mid) == 5                           # seconds 1..5; the tick at 5.9 s is not yet seen at 5 s
    assert mid.tolist() == [10.25, 10.25, 11.25, 11.25, 12.25]
    assert hs[0] == pytest.approx(0.5 / 20.5 * 1e4)


# ---------------------------------------------------------------------------------------------------------------------
# histdata clock: raw stamps are UTC-5 or UTC-4, measured per trading week (hd.offsets_from, hd.read_month)

import io                                                      # noqa: E402
import zipfile                                                 # noqa: E402

import pandas as pd                                            # noqa: E402

from g10desk.data import histdata as hd                        # noqa: E402


def month_zip(path, rows):
    buf = io.StringIO()
    for stamp, bid, ask in rows:
        buf.write(f"{stamp},{bid:.6f},{ask:.6f},0\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("DAT_ASCII_EURUSD_T_X.csv", buf.getvalue())


def utc_ms(*args):
    return int(dt.datetime(*args, tzinfo=dt.timezone.utc).timestamp() * 1000)


def raw_stamps(stamps):
    return pd.to_datetime(pd.Series(stamps), format="%Y%m%d %H%M%S%f")


def test_week_offsets_are_4_hours_for_summer_weeks_and_5_hours_for_winter_weeks():
    # a week's offset is 17:00 New York in UTC minus the raw hour of Sunday's first tick (else Friday's last tick + 1 h)
    off = hd.offsets_from(raw_stamps([
        "20260111 170003500", "20260112 120000000",            # January: the week opens at raw 17:00 = 22:00 UTC -> 5
        "20260614 170003500", "20260615 120000000",            # June: raw 17:00 = 21:00 UTC -> 4
        "20260315 160005000",                                  # 15 Mar 2026: US clocks already forward, stamps UTC-5 -> 5
        "20260329 170004000",                                  # 29 Mar 2026: stamps now UTC-4 -> 4
        "20161030 170006000",                                  # 30 Oct 2016: EU clocks back, US not yet, stamps UTC-4 -> 4
        "20260327 155958000",                                  # Friday only, last tick 15:59:58 (week of 22 Mar) -> 5
        "20260410 165959000"]))                                # Friday only, last tick 16:59:59 (week of 5 Apr) -> 4
    assert off == {"2026-01-11": 5, "2026-06-14": 4, "2026-03-15": 5, "2026-03-29": 4, "2016-10-30": 4,
                   "2026-03-22": 5, "2026-04-05": 4}


def test_a_summer_stamp_converts_with_utc_minus_4_and_a_winter_stamp_with_utc_minus_5(tmp_path):
    p = tmp_path / "m.zip"
    stamps = ["20260615 120000000", "20260115 120000000", "20260614 170003500", "20260111 170003500"]
    month_zip(p, [(x, 1.1, 1.1001) for x in stamps])
    ts, bid, ask = hd.read_month(p, "EURUSD", offsets={"2026-06-14": 4, "2026-01-11": 5})
    assert ts[0] == utc_ms(2026, 6, 15, 16)                    # 12:00 stamped in June is 16:00 UTC (UTC-4)
    assert ts[1] == utc_ms(2026, 1, 15, 17)                    # 12:00 stamped in January is 17:00 UTC (UTC-5)
    # the market opens on Sunday at 17:00 New York time: 21:00 UTC in summer, 22:00 UTC in winter (the rule's hours)
    assert ts[2] == utc_ms(2026, 6, 14, 21, 0, 3) + 500
    assert ts[3] == utc_ms(2026, 1, 11, 22, 0, 3) + 500
    assert qc.expected_hour(dt.date(2026, 6, 14), 21) and not qc.expected_hour(dt.date(2026, 6, 14), 20)
    assert qc.expected_hour(dt.date(2026, 1, 11), 22) and not qc.expected_hour(dt.date(2026, 1, 11), 21)
    # the same stamps through offsets measured from their own rows give the same UTC times
    measured = hd.offsets_from(raw_stamps(stamps))
    assert measured == {"2026-06-14": 4, "2026-01-11": 5}
    assert hd.read_month(p, "EURUSD", offsets=measured)[0].tolist() == ts.tolist()


# ---------------------------------------------------------------------------------------------------------------------
# a synthetic Parquet store through the unit, coverage, weekend and triangular code

@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(hd, "TICKS", tmp_path / "ticks")
    monkeypatch.setattr(qc, "CACHE", tmp_path / "cache")
    return tmp_path


def write_ticks(pair, day, mid_pts, ts, half_pts=1):
    mid_pts = np.rint(mid_pts).astype(np.int64)
    hd.write_day(pair, day, ts, (mid_pts - half_pts).astype(np.int32), (mid_pts + half_pts).astype(np.int32))


def seconds(day, h0, h1, step=1):
    t0 = utc_ms(day.year, day.month, day.day, h0)
    return t0 + np.arange(0, (h1 - h0) * 3_600_000, step * 1000, dtype=np.int64)


def span(day, t0_s, t1_s, first=0.0, step=2.0):
    """Tick times (ms) every `step` seconds from `t0_s + first` to before `t1_s`, seconds of the UTC day."""
    return utc_ms(day.year, day.month, day.day) + (np.arange(t0_s + first, t1_s, step) * 1000).astype(np.int64)


def test_unit_coverage_weekend_and_gaps_on_a_synthetic_week(store):
    tue, fri, sun = dt.date(2026, 6, 16), dt.date(2026, 6, 19), dt.date(2026, 6, 21)
    rng = np.random.default_rng(3)

    def path(ts):
        return 110_000 * np.cumprod(1 + rng.normal(0, 0.3, len(ts)) * 1e-4)

    ts = seconds(tue, 0, 24, 2)
    write_ticks("EURUSD", tue, path(ts), ts)
    ts = seconds(fri, 0, 21, 2)                                        # closes 20:59:58
    write_ticks("EURUSD", fri, path(ts), ts)
    ts = np.concatenate([span(sun, 21 * 3600, 22 * 3600, 2.5), span(sun, 23 * 3600, 24 * 3600, 2.5)])   # hour 22 empty
    write_ticks("EURUSD", sun, path(ts), ts)
    u = qc.run_unit("EURUSD", "year")
    t = u["table"]
    assert t["date"].tolist() == [tue, fri, sun] and t["n_ticks"].tolist() == [43200, 37800, 3598]
    assert t["n_ms_nonzero"].tolist() == [0, 0, 3598] and t["n_crossed"].sum() == 0 and t["n_locked"].sum() == 0
    assert t["max_gap_s"].tolist() == [2.0, 2.0, 3604.0]
    assert len(u["rollover"]) == 2 * 180                                # us_dst: Mon-Fri and Mon-Thu rows of 180 minutes
    assert set(u["rollover"]["group"]) == {"us_dst"} and set(u["profile"]["season"]) == {"all", "uk_summer"}
    assert len(u["profile"]) == 2 * 288
    assert u["profile"]["median_half_spread_bp"].iloc[0] == pytest.approx(2 / 220_000 * 1e4, rel=0.01)
    assert len(u["gaps"]) == 1 and u["gaps"].iloc[0]["end_ts"] - u["gaps"].iloc[0]["start_ts"] == 3_604_000
    cov, miss, daily = qc.coverage_tables({("EURUSD", "year"): u}, dt.date(2026, 6, 21))
    jun = cov[(cov["pair"] == "EURUSD") & (cov["month"] == "2026-06")].iloc[0]
    # 1-21 June 2026: Mon-Thu 24 h on 12 days, Friday 21 h on 3 days, Sunday 3 h (US daylight saving) on 3 days
    assert jun["expected_hours"] == 12 * 24 + 3 * 21 + 3 * 3
    assert jun["hours_with_ticks"] == 24 + 21 + 2                       # Tuesday, Friday, and Sunday hours 21 and 23
    assert jun["missing_hours_other"] == 1 and jun["missing_hours_no_day_file"] == 360 - 47 - 1   # Sunday 22:00 is the one other
    wed = miss[miss["hour_utc"].str.startswith("2026-06-17")]
    assert len(wed) == 24 and set(wed["reason"]) == {"no_day_file"}
    sun_miss = miss[miss["hour_utc"].str.startswith("2026-06-21")]
    assert sun_miss["hour_utc"].tolist() == ["2026-06-21T22:00Z"] and sun_miss["reason"].tolist() == ["gap_between_ticks"]
    assert daily["expected_hours_with_ticks"].tolist() == [24, 21, 2]
    wk = qc.weekend_table({("EURUSD", "year"): u}, dt.date(2026, 6, 21))
    r = wk[wk["saturday"] == "2026-06-20"].iloc[0]
    assert r["rule_open_utc"] == "21:00" and r["rule_close_utc"] == "21:00"
    assert r["open_delay_min"] == pytest.approx(2.5 / 60, abs=0.01) and r["close_delay_min"] == pytest.approx(-2 / 60, abs=0.01)
    assert not r["open_clock_off"] and not r["close_clock_off"]
    assert r["gap_hours"] == pytest.approx(48.0, abs=0.01)
    gaps = qc.gap_table({("EURUSD", "year"): u}, dt.date(2026, 6, 21))
    assert len(gaps) == 1 and gaps.iloc[0]["gap_minutes"] == pytest.approx(3604 / 60) and not gaps.iloc[0]["weekend_closure"]


def test_run_triangular_on_a_synthetic_store(store):
    day = dt.date(2026, 6, 16)
    ts = seconds(day, 10, 12)
    rng = np.random.default_rng(5)
    eurusd = 110_000 * np.cumprod(1 + rng.normal(0, 0.3, len(ts)) * 1e-4)
    usdjpy = 150_000 * np.cumprod(1 + rng.normal(0, 0.3, len(ts)) * 1e-4)
    eurusd, usdjpy = np.rint(eurusd), np.rint(usdjpy)
    write_ticks("EURUSD", day, eurusd, ts)
    write_ticks("USDJPY", day, usdjpy, ts)
    cross = eurusd / 1e5 * usdjpy / 1e3                                # EURJPY price
    write_ticks("EURJPY", day, np.rint(cross * 1e3), ts, half_pts=5)    # 0.005 yen each side: 0.6 bp quoted spread
    out = qc.run_triangular("EURJPY", "year")
    tab = out["table"]
    assert set(tab["window"]) == {"all_hours", "utc_07_21"} and set(tab["month"]) == {"2026-06"}
    a = tab[tab["window"] == "all_hours"].iloc[0]
    assert a["n_days"] == 1 and a["n_seconds"] == 7200
    assert abs(a["gap_median_bp"]) < 0.1 and abs(a["gap_p01_bp"]) < 0.2 and abs(a["gap_p99_bp"]) < 0.2
    assert a["median_quoted_spread_bp"] == pytest.approx(1e-2 / 165 * 1e4, rel=0.05)
    assert a["share_abs_gap_above_threshold"] == 0.0
    shifted = np.rint(cross * (1 + 2e-4) * 1e3)                        # cross 2 bp above its legs
    write_ticks("EURJPY", day, shifted, ts, half_pts=5)
    b = qc.run_triangular("EURJPY", "year")["table"].query("window == 'all_hours'").iloc[0]
    assert b["gap_median_bp"] == pytest.approx(2.0, abs=0.1) and b["share_abs_gap_above_threshold"] == 1.0
    assert qc.run_triangular("EURGBP", "year") is None                 # no EURGBP / GBPUSD data: nothing to check
