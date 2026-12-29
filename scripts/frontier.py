"""The third family's risk-return frontier, post hoc (docs/prereg.md, note of 2 Nov 2026): for each window, C3's and
the impact-aware rule's mean daily P&L against mean 1-hour risk over the gamma grid (`harness frontier`), and the
impact-aware rule's P&L at the risk C3 carries at its registered-rule gamma (C3 as run in the family's own folder, on
the same days and streams), the impact-aware curve interpolated in log gamma between the two grid points that
bracket that risk, with a day-level bootstrap interval (2,000 resamples of days). Context only; client flow is
simulated.

    python scripts/frontier.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk import analysis, harness                                  # noqa: E402

FULL = ROOT / "results" / "full"
WINDOWS = {"primary": ("i-frontier-dec-mar", "i-dec-mar"), "secondary": ("i-frontier-jul-oct", "i-jul-oct")}
C3 = "tier adverse selection (C3)"
B = 2000


def curves(fr):
    """Day means (days x gammas) of total and risk for each rule."""
    tot, risk = analysis.day_means(fr, "total"), analysis.day_means(fr, "risk_1h")
    out = {}
    for rule, prefix in (("C3", "C3, gamma "), ("impact-aware", "impact-aware, gamma ")):
        cols = [f"{prefix}{g:g}" for g in harness.GAMMA_GRID]
        out[rule] = (tot[cols].to_numpy(), risk[cols].to_numpy())
    return out


def at_risk(target, tot, risk):
    """P&L of a curve (means over days, one point per gamma) at `target` risk. Risk falls with gamma: between the two
    grid points that bracket the target, risk and P&L both move linearly in log gamma, so P&L is linear in risk."""
    if not (risk.min() <= target <= risk.max()):
        return np.nan
    j = int(np.nonzero(risk <= target)[0][0])                    # first gamma whose risk is at or below the target
    if j == 0:
        return float(tot[0])
    w = (risk[j - 1] - target) / (risk[j - 1] - risk[j])
    return float(tot[j - 1] + w * (tot[j] - tot[j - 1]))


def window(fr_folder, fam_folder, rng):
    fr = pd.read_parquet(FULL / fr_folder / "runs.parquet")
    fam = pd.read_parquet(FULL / fam_folder / "runs.parquet")
    c = curves(fr)
    days = sorted(set(fr["day"]) & set(fam["day"]))
    c3_tot = analysis.day_means(fam, "total")[C3].loc[days].to_numpy()
    c3_risk = analysis.day_means(fam, "risk_1h")[C3].loc[days].to_numpy()
    idx = [sorted(set(fr["day"])).index(d) for d in days]
    lq_tot, lq_risk = c["impact-aware"][0][idx], c["impact-aware"][1][idx]

    def diff(sel):
        target = c3_risk[sel].mean()
        return at_risk(target, lq_tot[sel].mean(0), lq_risk[sel].mean(0)) - c3_tot[sel].mean()

    all_days = np.arange(len(days))
    point = diff(all_days)
    boot = np.array([diff(rng.integers(0, len(days), len(days))) for _ in range(B)])
    boot = boot[np.isfinite(boot)]
    usd = analysis.USD_K
    gamma_c3 = json.loads((FULL / fam_folder / "gamma_i.json").read_text())["gamma"]["c3"]
    return dict(days=len(days), gamma_c3_registered_rule=gamma_c3,
                c3_at_registered_gamma=dict(pnl_usd_k=float(c3_tot.mean() * usd), risk_1h_usd_k=float(c3_risk.mean() * usd)),
                curves={rule: [dict(gamma=g, pnl_usd_k=float(t * usd), risk_1h_usd_k=float(r * usd))
                               for g, t, r in zip(harness.GAMMA_GRID, c[rule][0].mean(0), c[rule][1].mean(0))]
                        for rule in c},
                impact_aware_minus_c3_at_c3_risk_usd_k=float(point * usd),
                bootstrap_95_usd_k=[float(np.percentile(boot, 2.5) * usd), float(np.percentile(boot, 97.5) * usd)],
                bootstrap_valid=int(boot.size))


def main():
    rng = np.random.default_rng(20261102)
    out = {}
    for name, (fr, fam) in WINDOWS.items():
        if (FULL / fr / "runs.parquet").exists() and (FULL / fam / "runs.parquet").exists():
            out[name] = window(fr, fam, rng)
            r = out[name]
            print(f"{name}: impact-aware minus C3 at C3's risk {r['impact_aware_minus_c3_at_c3_risk_usd_k']:+.1f} "
                  f"thousand USD a day (95% {r['bootstrap_95_usd_k'][0]:+.1f} to {r['bootstrap_95_usd_k'][1]:+.1f}), "
                  f"{r['days']} days", flush=True)
    out["note"] = "post hoc context, outside every family; thousand USD a day, simulated client flow"
    (FULL / "frontier.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
