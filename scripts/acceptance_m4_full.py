"""M4 in full: the seasonal covariance forecast (g10desk/seasonal.py) out of sample, against the first family's pooled
forecast (30-second covariance over the 20 previous days, g10desk/desk.py), on the primary sample's 60 evaluation days.
Both are judged on the same realised measure, the day's 30-second log returns over 07:00-21:00 UTC.

- Daily: realised variance of a portfolio regressed on its forecast across days (Mincer-Zarnowitz; intercept 0 and slope
  1 for an unbiased forecast, joint F-test with HC1 errors), for an equal-weight book, each currency and 50 random
  portfolios.
- Hourly: the same over every (day, hour), and the ratio of realised to forecast variance by hour of the window.
- Hourly 99% VaR (normal quantile) of the same portfolios' hourly returns: Kupiec's coverage test and Christoffersen's
  independence test on the hit sequence in time order.
Output: results/full/acceptance_m4_full.json."""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk import desk, harness, seasonal                             # noqa: E402
from g10desk.market import CCY                                          # noqa: E402

Z99 = stats.norm.ppf(0.99)


def mz(f, r):
    x = sm.add_constant(np.asarray(f))
    fit = sm.OLS(np.asarray(r), x).fit(cov_type="HC1")
    test = fit.f_test("const = 0, x1 = 1")
    return dict(intercept=float(fit.params[0]), slope=float(fit.params[1]), slope_se=float(fit.bse[1]),
                r2=float(fit.rsquared), joint_p=float(test.pvalue), mean_ratio=float(np.mean(np.asarray(r) / f)))


def kupiec(hits, p=0.01):
    n, x = hits.size, int(hits.sum())
    phat = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = ((n - x) * np.log(1 - phat) if phat < 1 else 0.0) + (x * np.log(phat) if x > 0 else 0.0)
    lr = -2 * (ll0 - ll1)
    return dict(n=n, exceed=x, rate=phat, lr=float(lr), p=float(stats.chi2.sf(lr, 1)))


def christoffersen(hits):
    """Independence of the hit sequence (first-order Markov alternative)."""
    h = hits.astype(int)
    n = np.zeros((2, 2))
    for a, b in zip(h[:-1], h[1:]):
        n[a, b] += 1
    p01 = n[0, 1] / max(n[0].sum(), 1)
    p11 = n[1, 1] / max(n[1].sum(), 1)
    p = (n[0, 1] + n[1, 1]) / max(n.sum(), 1)

    def ll(q, k1, k0):
        return (k0 * np.log(1 - q) if k0 > 0 and q < 1 else 0.0) + (k1 * np.log(q) if k1 > 0 and q > 0 else 0.0)
    lr = -2 * (ll(p, n[0, 1] + n[1, 1], n[0, 0] + n[1, 0]) - ll(p01, n[0, 1], n[0, 0]) - ll(p11, n[1, 1], n[1, 0]))
    return dict(n11=int(n[1, 1]), lr=float(lr), p=float(stats.chi2.sf(lr, 1)))


def main():
    full = ROOT / "results" / "full"
    per = harness.Period(dt.date(2026, 4, 1), dt.date(2026, 6, 30), full / "apr-jun", stats_cache=full / "apr-jun" / "cache")
    days = harness.trading_days(seasonal.HAR_FIRST, dt.date(2026, 6, 30))
    model = seasonal.Model(days, full / "seasonal" / "cache")
    rng = np.random.default_rng(4)
    ports = {"equal weight": np.ones(9)}
    ports.update({c: np.eye(9)[i] for i, c in enumerate(CCY)})
    rand = rng.normal(size=(50, 9))
    names = list(ports) + [f"random {j}" for j in range(50)]
    wts = np.vstack([np.array(list(ports.values())), rand])
    per_hour = seasonal.N30 // (seasonal.H1 - seasonal.H0)
    rows = {"seasonal": {"day_f": [], "hour_f": []}, "pooled": {"day_f": [], "hour_f": []}}
    day_r, hour_r, hour_ret, p_used, har = [], [], [], [], []
    for d in per.eval_days:
        fc = model.forecast(d)
        p_used.append(fc.p)
        har.append(fc.har.tolist())
        c5 = fc.cov5()
        cal = per.calibration(d)
        r30 = model.r30(d)
        rc = r30.T @ r30
        day_r.append(np.einsum("pi,ij,pj->p", wts, rc, wts))
        rows["seasonal"]["day_f"].append(np.einsum("pi,ij,pj->p", wts, fc.daily(), wts))
        rows["pooled"]["day_f"].append(np.einsum("pi,ij,pj->p", wts, cal.sigma * seasonal.W, wts))
        hr, hf_s, hf_p, hret = [], [], [], []
        for h in range(seasonal.H1 - seasonal.H0):
            seg = r30[h * per_hour:(h + 1) * per_hour]
            hr.append(np.einsum("pi,ij,pj->p", wts, seg.T @ seg, wts))
            hret.append(wts @ seg.sum(axis=0))
            hf_s.append(np.einsum("pi,ij,pj->p", wts, c5[h * 12:(h + 1) * 12].sum(axis=0) * 300.0, wts))
            hf_p.append(np.einsum("pi,ij,pj->p", wts, cal.sigma * 3600.0, wts))
        hour_r.append(hr)
        hour_ret.append(hret)
        rows["seasonal"]["hour_f"].append(hf_s)
        rows["pooled"]["hour_f"].append(hf_p)
        print(d, "P", fc.p, flush=True)
    day_r = np.array(day_r)                                   # (days, ports)
    hour_r = np.array(hour_r)                                 # (days, hours, ports)
    hour_ret = np.array(hour_ret)
    out = {"n_days": len(per.eval_days), "fff_harmonics": p_used, "har_coefficients": har, "results": {}}
    for kind in ("seasonal", "pooled"):
        dfc = np.array(rows[kind]["day_f"])
        hfc = np.array(rows[kind]["hour_f"])
        res = {"daily": {}, "hourly": {}, "var99": {}}
        for j, name in enumerate(names):
            dm = mz(dfc[:, j], day_r[:, j])
            hm = mz(hfc[:, :, j].ravel(), hour_r[:, :, j].ravel())
            hits = (hour_ret[:, :, j] < -Z99 * np.sqrt(hfc[:, :, j])).ravel()
            entry = dict(kupiec(hits), independence=christoffersen(hits))
            if j < len(ports):
                res["daily"][name], res["hourly"][name], res["var99"][name] = dm, hm, entry
            else:
                for key, val in (("daily", dm), ("hourly", hm), ("var99", entry)):
                    res[key].setdefault("random", []).append(val)
        for key in ("daily", "hourly"):
            rnd = res[key].pop("random")
            res[key]["random portfolios (median of 50)"] = {k: float(np.median([r[k] for r in rnd])) for k in rnd[0]}
            res[key]["random portfolios rejected at 5%"] = int(sum(r["joint_p"] < 0.05 for r in rnd))
        rnd = res["var99"].pop("random")
        res["var99"]["random portfolios (median rate)"] = float(np.median([r["rate"] for r in rnd]))
        res["var99"]["random portfolios, Kupiec rejected at 5%"] = int(sum(r["p"] < 0.05 for r in rnd))
        res["var99"]["random portfolios, independence rejected at 5%"] = int(sum(r["independence"]["p"] < 0.05
                                                                                for r in rnd))
        ew = 0
        res["ratio_by_hour_equal_weight"] = (hour_r[:, :, ew] / hfc[:, :, ew]).mean(axis=0).tolist()
        out["results"][kind] = res
    path = full / "acceptance_m4_full.json"
    path.write_text(json.dumps(out, indent=1))
    for kind in ("seasonal", "pooled"):
        r = out["results"][kind]
        print(kind, "daily EW", {k: round(v, 3) for k, v in r["daily"]["equal weight"].items()})
        print(kind, "hourly EW", {k: round(v, 3) for k, v in r["hourly"]["equal weight"].items()})
        print(kind, "VaR EW", r["var99"]["equal weight"])
        print(kind, "ratio by hour", np.round(r["ratio_by_hour_equal_weight"], 2).tolist())


if __name__ == "__main__":
    main()
