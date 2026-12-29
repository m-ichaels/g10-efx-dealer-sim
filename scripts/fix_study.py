"""M13 study: client orders at the WM/R fix on every evaluation day of the primary sample (1 Apr - 30 Jun 2026), in each
of the nine currencies, both sides, two order sizes and three impact settings. Order sizes and impact are assumptions
(no public source gives a dealer's fix flow or its impact): the base impact is C6's world (kappa 0.005 bp per USD m for
EUR, scaled by each currency's half-spread; a 60-second half-life; nothing permanent), then a slow decay and a 30%
permanent share. For executing inside the window, pre-hedging a share phi over the 15 minutes before it, or trading
after it: the fix impact the client pays, the desk's P&L and its standard deviation (bp of the order), the pre-hedge
exposure against the policy's limit, and the attribution's largest error. Differences against executing in the window
are paired by day (currencies and sides averaged within a day). Output: results/m13/fix_study.json."""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk import fix                                                   # noqa: E402
from g10desk.market import CCY                                          # noqa: E402

SIZES = (100.0, 500.0)
POLICIES = (("in the window", "window", 0.0), ("pre-hedge 25%", "pre", 0.25), ("pre-hedge 50%", "pre", 0.5),
            ("pre-hedge 100%", "pre", 1.0), ("after the window", "after", 0.0))
IMPACTS = {"base (C6 world)": fix.Impact(), "slow decay (100 a day)": fix.Impact(beta=100 / 86_400),
           "30% permanent": fix.Impact(theta=0.3)}


def days():
    base = json.loads((ROOT / "results" / "full" / "apr-jun" / "comparisons.json").read_text())
    return [dt.date.fromisoformat(d) for d in base["days"]]


def main():
    rows = []
    for day in days():
        w, fix_row = fix.day_paths(day)
        ref = fix_row - fix.WINDOW_S - fix.PRE_S
        hs = w.half_spread_bp
        scale = np.median(hs, axis=0) / np.median(hs[:, 0])
        for c, ccy in enumerate(CCY):
            mid = w.value[:, c] / w.value[ref, c]
            for iname, imp in IMPACTS.items():
                imp_c = fix.Impact(kappa=imp.kappa * scale[c], beta=imp.beta, theta=imp.theta)
                for size in SIZES:
                    for pname, policy, phi in POLICIES:
                        q = fix.schedule(policy, mid.size, fix_row, size, phi)
                        for side in (1, -1):
                            r = fix.run(mid, hs[:, c], fix_row, q, side, imp_c)
                            rows.append(dict(day=day.isoformat(), ccy=ccy, impact=iname, size=size, policy=pname,
                                             phi=phi, side=side, pnl=r["pnl"] / size * 1e4,
                                             client=r["client_impact"] / size * 1e4,
                                             move=r["market_move"] / size * 1e4,
                                             execution=r["execution"] / size * 1e4,
                                             pre=r["pre_exposure"],
                                             err=abs(r["pnl"] - r["client_impact"] - r["market_move"] - r["execution"])))
    df = pd.DataFrame(rows)
    out = {"days": int(df["day"].nunique()), "currencies": list(CCY), "sizes_usd_m": list(SIZES),
           "attribution_max_error_usd_m": float(df["err"].max()),
           "pre_exposure_within_limit": bool((df["pre"] <= df["phi"] * df["size"] + 1e-9).all()), "cells": {}}
    for (iname, size, pname), g in df.groupby(["impact", "size", "policy"], sort=False):
        ref = df[(df["impact"] == iname) & (df["size"] == size) & (df["policy"] == "in the window")]
        by_day = g.groupby("day")[["client", "pnl"]].mean()
        ref_day = ref.groupby("day")[["client", "pnl"]].mean()
        d_client = (by_day["client"] - ref_day["client"]).to_numpy()
        n = d_client.size
        out["cells"][f"{iname} | {size:.0f} | {pname}"] = dict(
            client_impact_bp=float(g["client"].mean()), desk_pnl_bp=float(g["pnl"].mean()),
            desk_pnl_sd_bp=float(g["pnl"].std(ddof=1)), market_move_bp=float(g["move"].mean()),
            execution_bp=float(g["execution"].mean()), pre_exposure_usd_m=float(g["pre"].max()),
            client_vs_window_bp=float(d_client.mean()),
            client_vs_window_se_bp=float(d_client.std(ddof=1) / np.sqrt(n)) if n > 1 else None)
    path = ROOT / "results" / "m13" / "fix_study.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "cells"})
    for k, v in out["cells"].items():
        print(f"{k:58s} client {v['client_impact_bp']:6.3f}  desk {v['desk_pnl_bp']:6.3f} (sd {v['desk_pnl_sd_bp']:5.2f})"
              f"  vs window {v['client_vs_window_bp']:+6.3f}")


if __name__ == "__main__":
    main()
