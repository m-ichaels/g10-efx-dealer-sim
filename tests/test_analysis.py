"""Pre-registered statistics: a comparison whose P&L is not finite on some day is invalid and stays out of Holm."""
import numpy as np
import pandas as pd

from g10desk import analysis


def _runs(totals):
    rows = [dict(day=f"2026-04-{d + 1:02d}", seed=s, policy=p, total=v[d] + 0.1 * s, risk_1h=0.0,
                 internalisation=0.0, hedge_spread=0.0, hedge_impact=0.0, inventory=0.0, spread=0.0)
            for p, v in totals.items() for d in range(len(v)) for s in range(2)]
    return pd.DataFrame(rows)


def test_nonfinite_comparison_is_invalid_and_outside_holm():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 30)
    totals = {"multi-currency optimal": base + 5.0, "single-currency optimal": base,
              "back-to-back": base - 0.01 * rng.normal(0, 1, 30),
              "multi-currency + tier adverse selection": np.where(np.arange(30) == 3, np.nan, base + 1.0)}
    out = analysis.analyse(_runs(totals))
    assert out["C3"]["invalid"] and out["C3"]["p"] is None and out["C3"]["holm_reject_at_5pct"] is None
    assert not out["C3"]["beats"] and out["C3"]["nonfinite_days"] == 1
    assert out["C1"]["holm_reject_at_5pct"] and out["C1"]["beats"]      # +5 a day on unit noise
    # Holm over the two valid comparisons only: C2's p is compared with 0.05 / 1 after C1's with 0.05 / 2
    valid = [out[c]["p"] for c in ("C1", "C2")]
    assert list(analysis.holm(np.array(valid))) == [out["C1"]["holm_reject_at_5pct"], out["C2"]["holm_reject_at_5pct"]]


def test_paired_is_unchanged_for_finite_data():
    d = np.array([1.0, 2.0, 0.5, 1.5])
    r = analysis.paired(d)
    assert not r.get("invalid") and np.isclose(r["mean"], 1.25) and np.isclose(r["se"], d.std(ddof=1) / 2)
