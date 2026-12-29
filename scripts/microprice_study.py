"""The micro-price on Dukascopy's EURUSD top of book (g10desk/microprice.py): estimated on the first half of the
complete days fetched in the primary sample's window (07:00-21:00 UTC), evaluated out of sample on the second half,
as in Stoikov's validation:
the adjustment G* against the realised mean mid move by state at 1, 5 and 10 minutes, and the mean squared error of
predicting the mid at those horizons with the mid, the size-weighted mid and the micro-price.

    python scripts/microprice_study.py EURUSD 2026-04-01 2026-06-30
Output: results/micro/microprice_<pair>.json."""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk import microprice as mp                                   # noqa: E402
from g10desk.data import dukascopy as dk                               # noqa: E402

HORIZONS = (60, 300, 600)


def main(pair, lo, hi):
    days = [d for d in dk.days_between(dt.date.fromisoformat(lo), dt.date.fromisoformat(hi)) if d.weekday() < 5]
    frames = [(d, mp.window_ticks(pair, d)) for d in days]
    frames = [(d, f) for d, f in frames if f is not None and len(f) > 1000]
    n_fit = len(frames) // 2
    if n_fit < 5:
        raise SystemExit(f"{len(frames)} complete days: too few to fit and test")
    spread = np.concatenate([(f["ask"] - f["bid"]).to_numpy() for _, f in frames[:n_fit]])
    edges = np.unique(np.percentile(spread, [33.3, 66.7]).round())            # three spread states, in points
    fit_days, test_days = frames[:n_fit], frames[n_fit:]
    g, info = mp.estimate([f for _, f in fit_days], edges)
    m = len(edges) + 1
    rows = {h: {"sum": np.zeros((mp.N_IMB, m)), "n": np.zeros((mp.N_IMB, m))} for h in HORIZONS}
    mse = {h: {"mid": 0.0, "weighted mid": 0.0, "micro-price": 0.0, "n": 0} for h in HORIZONS}
    for _, f in test_days:
        ib, sb, moves = mp.future_moves(f, edges, HORIZONS)
        imb = f["bid_vol"].to_numpy() / np.maximum(f["bid_vol"].to_numpy() + f["ask_vol"].to_numpy(), 1e-12)
        spread_pts = (f["ask"] - f["bid"]).to_numpy()
        w_adj = (2 * imb - 1) * spread_pts                                # weighted mid - mid = (I - 1/2) S points
        for h, mv in moves.items():
            ok = np.isfinite(mv)
            np.add.at(rows[h]["sum"], (ib[ok], sb[ok]), mv[ok])
            np.add.at(rows[h]["n"], (ib[ok], sb[ok]), 1.0)
            mse[h]["mid"] += float((mv[ok] ** 2).sum())
            mse[h]["weighted mid"] += float(((mv[ok] - w_adj[ok]) ** 2).sum())
            mse[h]["micro-price"] += float(((mv[ok] - g[ib[ok], sb[ok]]) ** 2).sum())
            mse[h]["n"] += int(ok.sum())
    out = dict(pair=pair, fit_days=[str(d) for d, _ in fit_days], test_days=[str(d) for d, _ in test_days],
               spread_edges_points=edges.tolist(), n_imbalance=mp.N_IMB, transitions=info["n"],
               g_star_half_points=g.tolist(), g1_half_points=info["g1"].tolist(), out_of_sample={})
    for h in HORIZONS:
        mean = rows[h]["sum"] / np.maximum(rows[h]["n"], 1)
        n = mse[h].pop("n")
        out["out_of_sample"][str(h)] = dict(
            mean_move_by_state=mean.tolist(), n_by_state=rows[h]["n"].tolist(),
            mse=dict((k, v / max(n, 1)) for k, v in mse[h].items()),
            r2_micro_vs_mid=1 - mse[h]["micro-price"] / max(mse[h]["mid"], 1e-12))
    path = ROOT / "results" / "micro" / f"microprice_{pair}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"{pair}: {len(fit_days)} fit days, {len(test_days)} test days, spread edges {edges.tolist()} points")
    print("G* (half-points), rows imbalance, columns spread:", np.round(g, 3).tolist())
    for h in HORIZONS:
        print(h, "s:", {k: round(v, 4) for k, v in out["out_of_sample"][str(h)]["mse"].items()},
              "R2 micro vs mid", round(out["out_of_sample"][str(h)]["r2_micro_vs_mid"], 4))


if __name__ == "__main__":
    main(*sys.argv[1:4])
