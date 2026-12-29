"""Why C6 is invalid: the stationary impact-aware rule of arXiv:2601.13421 hedges on p_E = -(2A - k(1 - B0)) q - B0 x,
which pushes inventory away from zero in any currency where k(1 - B0) exceeds 2A (the desk's own price impact, net
of its decay over the inventory's horizon, outweighs its inventory aversion). For every evaluation day of the C6 run,
2 A_ii and keff_i = k_i (1 - B0_i) per currency at the pre-registered gamma. Output: results/full/c6-impact/stability.json.
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk import desk, harness                                       # noqa: E402
from g10desk.market import CCY                                          # noqa: E402


def main(lo=dt.date(2026, 4, 1), hi=dt.date(2026, 6, 30), folder="c6-impact"):
    out_dir = ROOT / "results" / "full" / folder
    per = harness.Period(lo, hi, out_dir, stats_cache=ROOT / "results" / "full" / "apr-jun" / "cache")
    days = {}
    for d in per.eval_days:
        cal = per.calibration(d)
        mu, _ = per.mu(d, cal)
        pol = desk.impact_policies(cal, harness.WORLD_C6, gamma=per.gamma(), mu=mu)[1]
        two_a = 2 * np.diag(pol.a)
        days[d.isoformat()] = dict(two_a=two_a.tolist(), keff=pol.keff.tolist(), b0=pol.b0.tolist(),
                                   unstable=[c for c, x, k in zip(CCY, two_a, pol.keff) if k >= x])
    ratio = np.array([np.array(v["keff"]) / np.array(v["two_a"]) for v in days.values()])
    res = dict(gamma=per.gamma(), world=str(harness.WORLD_C6), currencies=list(CCY),
               days_with_an_unstable_currency=sum(bool(v["unstable"]) for v in days.values()), n_days=len(days),
               keff_over_two_a_median=dict(zip(CCY, np.median(ratio, axis=0).round(3).tolist())),
               keff_over_two_a_min=dict(zip(CCY, ratio.min(axis=0).round(3).tolist())), days=days)
    (out_dir / "stability.json").write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != "days"})


if __name__ == "__main__":
    main()
