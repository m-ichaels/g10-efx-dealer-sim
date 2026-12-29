"""Replay bundles for the dashboards (results/replays/<day>/replay.npz and summary.json, the format dashboard/common.py
reads): the desk of C3 (multi-currency rule with tier adverse selection, last look) on one event day and one stress day,
07:00-21:00 UTC, calibrated walk-forward on earlier days only.

- Event day: 17 Jun 2026, FOMC statement at 18:00 UTC (meeting of 16-17 June on the Federal Reserve's calendar). US CPI
  release dates could not be confirmed from an official source (bls.gov refuses automated access).
- Stress day: 15 Jan 2015, the SNB removes the EUR/CHF floor (USDCHF's first move beyond 50 bp at 09:30:58 UTC in
  Dukascopy's ticks; histdata's USDCHF then has no ticks until 10:32); calibrated on the trading days of January
  before it (fewer than the main sample's 20: the stress month is all the data there is).

Client flow is simulated."""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk import desk, flow, harness                                  # noqa: E402
from g10desk.universe import PAIRS                                      # noqa: E402

OUT = ROOT / "results" / "replays"
DAYS = {"2026-06-17": ("2026-05-15", "FOMC statement 18:00 UTC", "18:30"),
        "2015-01-15": ("2015-01-02", "SNB removes the EUR/CHF floor 09:30 UTC", "10:00")}
SEEDS = 4
MARKOUT_S = (0.1, 0.5, 1, 5, 10, 30, 60, 120, 300)


def replay(day_s, lead_s, label, focus, gamma):
    day, lead = dt.date.fromisoformat(day_s), dt.date.fromisoformat(lead_s)
    days = [d for d in harness.trading_days(lead, day)]
    prior = [d for d in days if d < day]
    per = harness.Period(lead, day, OUT / day_s / "work", lead_days=0)
    stats = [per.day_stats(d) for d in prior[-harness.CAL_DAYS:]]
    cal = desk.calibrate(stats)
    num, den = np.zeros(len(flow.TIERS)), np.zeros(len(flow.TIERS))
    for d in prior[-harness.CAL_DAYS:]:
        c = desk.calibrate([s for s in stats if s.day < d] or stats)
        n, m = desk.adverse_selection_sums(per.market(d), c, desk.policies(c, gamma=gamma)[3], 8_000_000 + d.toordinal())
        num, den = num + n, den + m
    mu, k_tier = desk.mu_from_sums(cal, num, den)
    pol = desk.policies(cal, gamma=gamma, mu=mu)[4]
    market = per.market(day)
    marks = []
    keep = None
    for s in range(SEEDS):
        st = flow.stream(int(day.strftime("%Y%m%d")) * 10 + s, market, desk.LAT, cal.pair_scale)
        res = desk.simulate(market, cal, st, pol)
        f, mk = desk.markouts(market, st, res, MARKOUT_S)
        marks.append((st["tier"][f], st["z"][f], mk))
        if s == 0:
            keep = (st, res)
    st, res = keep
    snap_rows = np.arange(len(res["snap_q"])) * desk.SNAP_EVERY
    folder = OUT / day_s
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "replay.npz", t_ms=market.t_ms[snap_rows], q=res["snap_q"], pnl=res["snap_pnl"],
                        pair_mid=market.pair_mid(snap_rows), req_t_ms=market.t_ms[st["row"]], req_tier=st["tier"],
                        req_pair=st["pair"], req_side=st["side"], req_z=st["z"], req_informed=st["informed"],
                        status=res["status"], delta=res["delta"], exec_row=res["exec_row"], pnl_fill=res["pnl"],
                        a=pol.a, b=pol.b, mu=pol.mu, alpha=cal.alpha, beta=cal.beta, sigma=cal.sigma,
                        limit=desk.LIMIT)
    tier, z, mk = (np.concatenate(x) for x in zip(*marks))
    nt = len(flow.TIERS)
    markout = [(np.bincount(tier, weights=z * mk[:, j], minlength=nt)
                / np.maximum(np.bincount(tier, weights=z, minlength=nt), 1e-12)).tolist() for j in range(len(MARKOUT_S))]
    summary = dict(day=day_s, label=label, focus=focus, calibration_days=[d.isoformat() for d in prior[-harness.CAL_DAYS:]],
                   gamma=gamma, n_seeds=SEEDS, markout_s=list(MARKOUT_S), tiers=[t["name"] for t in flow.TIERS],
                   k_tier=k_tier.tolist(),
                   policies={"multi-currency + tier adverse selection": {"markout_bp": markout}})
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    print(folder, label)


def main():
    g = json.loads((ROOT / "results" / "full" / "apr-jun" / "cache" / "gamma.json").read_text())["gamma"]
    for day_s, (lead_s, label, focus) in DAYS.items():
        replay(day_s, lead_s, label, focus, g)


if __name__ == "__main__":
    main()
