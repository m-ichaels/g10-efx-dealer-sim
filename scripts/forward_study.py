"""M14 study: forward points by covered interest parity over the year of data, and a corporate forward book.

Spot is each day's last mid before 15:00 UTC (histdata); rates are the official overnight fixings (g10desk/data/rates.py;
NZD's is the RBNZ's official cash rate as the BIS publishes it), the term rate held flat at their 5-day median
(rates.term_proxy). For each USD pair: the 1M (30-day) and 3M (91-day) points through the year, and
how far a basis error of 10 or 25 bp a year moves the outright (bp of spot). The corporate book (assumptions, stated:
one 25 USD m forward per pair a day, 1M or 3M at random, either side, struck at the parity forward with a 2 bp margin;
the desk hedges the spot delta and keeps the rate risk to maturity): its margin, and the daily P&L of rate moves (each
live contract revalued at that day's spot and remaining days, before and after the overnight fixings move).
Output: results/m14/forward_study.json."""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk import forwards as fw                                       # noqa: E402
from g10desk import market                                              # noqa: E402
from g10desk.data import rates                                          # noqa: E402

PAIRS = list(market.USD_PAIRS)
TENORS = (30, 91)
NOTIONAL_USD_M, MARGIN_BP = 25.0, 2.0


def legs(pair):
    return pair[:3], pair[3:]


def daily_spot(days):
    rows = {}
    for day in days:
        mids = {}
        for pair in PAIRS:
            try:
                ts, bid, ask = market.ticks_hd(pair, day, 14, 14)
            except FileNotFoundError:                       # a day histdata does not have
                break
            if len(ts):
                mids[pair] = float((bid[-1] + ask[-1]) / 2)
        if len(mids) == len(PAIRS):
            rows[pd.Timestamp(day)] = mids
    return pd.DataFrame(rows).T


def main():
    days = [d.date() for d in pd.bdate_range("2025-11-03", "2026-10-23")]
    spot = daily_spot(days)
    ovn = rates.term_proxy(rates.overnight("2025-10-01", "2026-10-31")).reindex(spot.index, method="ffill")
    out = {"days": int(len(spot)), "pairs": PAIRS, "rates_sources": rates.sources(), "points": {}, "basis_bp_of_spot": {}}
    for pair in PAIRS:
        b, q = legs(pair)
        for tenor in TENORS:
            pts = [fw.points(spot.loc[t, pair], b, q, ovn.loc[t].to_dict(), tenor) for t in spot.index]
            out["points"][f"{pair} {tenor}d"] = dict(mean=float(np.mean(pts)), first=float(pts[0]), last=float(pts[-1]))
            non_usd = b if b != "USD" else q
            t = spot.index[-1]
            s, r = spot.loc[t, pair], ovn.loc[t].to_dict()
            base = fw.forward(s, b, q, r, tenor)
            out["basis_bp_of_spot"][f"{pair} {tenor}d"] = {
                str(bp): float((fw.forward(s, b, q, r, tenor, {non_usd: bp}) - base) / s * 1e4) for bp in (-25, -10, 10, 25)}
    rng = np.random.default_rng(14)
    live, daily = [], []
    margin = 0.0
    idx = list(spot.index)
    for i, t in enumerate(idx):
        r = ovn.loc[t].to_dict()
        for pair in PAIRS:                                  # today's new contracts, struck at parity +- margin
            b, q = legs(pair)
            tenor, side = int(rng.choice(TENORS)), int(rng.choice([-1, 1]))
            s = spot.loc[t, pair]
            units = NOTIONAL_USD_M if b == "USD" else NOTIONAL_USD_M / s       # base units for 25 USD m
            fair = fw.forward(s, b, q, r, tenor)
            strike = fair * (1 + side * MARGIN_BP * 1e-4)  # a client buying base (side +1) pays the margin
            margin += NOTIONAL_USD_M * MARGIN_BP * 1e-4
            live.append(dict(pair=pair, b=b, q=q, units=-side * units, strike=strike, mature=t + pd.Timedelta(days=tenor)))
        if i + 1 == len(idx):
            break
        t1 = idx[i + 1]
        r1 = ovn.loc[t1].to_dict()
        pnl = 0.0
        for c in live:
            rem = (c["mature"] - t1).days
            if rem <= 0:
                continue
            s = spot.loc[t, c["pair"]]
            v0 = fw.value(c["units"], c["strike"], s, c["b"], c["q"], r, rem)
            v1 = fw.value(c["units"], c["strike"], s, c["b"], c["q"], r1, rem)
            pnl += (v1 - v0) / (s if c["q"] != "USD" else 1.0)  # quote currency to USD
        daily.append(pnl)
        live = [c for c in live if (c["mature"] - t1).days > 0]
    daily = np.array(daily)
    out["book"] = dict(contracts_a_day=len(PAIRS), notional_usd_m=NOTIONAL_USD_M, margin_bp=MARGIN_BP,
                       margin_usd_m=float(margin), rate_pnl_usd_m=float(daily.sum()),
                       rate_pnl_daily_sd_usd_k=float(daily.std(ddof=1) * 1e3),
                       rate_pnl_worst_day_usd_k=float(daily.min() * 1e3))
    path = ROOT / "results" / "m14" / "forward_study.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["book"], indent=1))
    for k in ("EURUSD 91d", "USDJPY 91d", "GBPUSD 91d", "USDCHF 91d"):
        print(k, {kk: round(vv, 5) for kk, vv in out["points"][k].items()}, out["basis_bp_of_spot"][k])


if __name__ == "__main__":
    main()
