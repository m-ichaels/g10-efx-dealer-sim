"""M4 acceptance: the covariance forecast evaluated out of sample (Mincer-Zarnowitz). For every evaluation day of the
primary sample, the forecast is the covariance of 30-second currency returns pooled over the 20 previous complete days
(the desk's calibration) and the outcome is the same day's realised covariance. For an equal-weight portfolio, each
single currency and 50 random portfolios, realised variance is regressed on forecast variance across days; an unbiased
forecast has intercept 0 and slope 1 (joint F-test). Output: results/full/acceptance_m4.json."""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk import desk, harness                                       # noqa: E402
from g10desk.market import CCY                                          # noqa: E402


def realised(st):
    return (st.ss - np.outer(st.s, st.s) / st.n) / (st.n - 1) / (desk.RET_ROWS * desk.STEP_MS / 1000)


def mz(f, r):
    x = sm.add_constant(np.asarray(f))
    fit = sm.OLS(np.asarray(r), x).fit(cov_type="HC1")
    test = fit.f_test("const = 0, x1 = 1")
    return dict(intercept=float(fit.params[0]), slope=float(fit.params[1]), slope_se=float(fit.bse[1]),
                r2=float(fit.rsquared), joint_p=float(test.pvalue), mean_ratio=float(np.mean(np.asarray(r) / f)))


def main():
    per = harness.Period(dt.date(2026, 4, 1), dt.date(2026, 6, 30), ROOT / "results" / "full" / "apr-jun")
    fc, rl = [], []
    for d in per.eval_days:
        fc.append(per.calibration(d).sigma)
        rl.append(realised(per.day_stats(d)))
    rng = np.random.default_rng(4)
    portfolios = {"equal weight": np.ones(9)}
    portfolios.update({c: np.eye(9)[i] for i, c in enumerate(CCY)})
    random_w = rng.normal(size=(50, 9))
    out = {}
    for name, w in portfolios.items():
        out[name] = mz([w @ s @ w for s in fc], [w @ s @ w for s in rl])
    rand = [mz([w @ s @ w for s in fc], [w @ s @ w for s in rl]) for w in random_w]
    out["random portfolios (median of 50)"] = {k: float(np.median([r[k] for r in rand])) for k in rand[0]}
    out["random portfolios rejected at 5%"] = int(sum(r["joint_p"] < 0.05 for r in rand))
    res = dict(n_days=len(per.eval_days), forecast="pooled 30-second covariance of the 20 previous complete days",
               results=out)
    path = ROOT / "results" / "full" / "acceptance_m4.json"
    path.write_text(json.dumps(res, indent=1))
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
