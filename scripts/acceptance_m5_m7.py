"""M5 and M7 acceptance analyses on the primary sample (first EVAL_DAYS evaluation days, one stream each):

- M5: e-folding time of each currency's inventory under the C3 desk (autocorrelation of 10-second position snapshots),
  beside Butz and Oomen's model-implied internalisation horizons by pair (docs/calibration.md).
- M7: how well online learning ranks clients by toxicity: each client's posterior adverse move (the formula of
  g10desk/sim2.py's _client_mu, rebuilt from the fills' 60-second markouts) against its true informed share; the AUC of
  the posterior for "informed share above the tier's" within the informed tiers.

Output: results/full/acceptance_m5_m7.json. Client flow is simulated."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk import desk, flow, harness                                  # noqa: E402
from g10desk.market import CCY                                          # noqa: E402
import datetime as dt                                                   # noqa: E402

EVAL_DAYS = 12
BUTZ_OOMEN_MIN = {"EUR": 1.39, "JPY": 2, "GBP": 3, "CHF": 7, "AUD": 6, "CAD": 7, "NZD": 21, "SEK": 16, "NOK": 21}


def efold_minutes(x, step_s=10.0):
    x = x - x.mean()
    if np.allclose(x, 0):
        return None
    n = x.size
    acf = np.correlate(x, x, "full")[n - 1:] / np.arange(n, 0, -1)
    acf = acf / acf[0]
    below = np.nonzero(acf < np.exp(-1))[0]
    return float(below[0] * step_s / 60) if below.size else None


def auc(score, label):
    pos, neg = score[label], score[~label]
    if pos.size == 0 or neg.size == 0:
        return None
    return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


def main():
    per = harness.Period(dt.date(2026, 4, 1), dt.date(2026, 6, 30), ROOT / "results" / "full" / "apr-jun")
    gamma = per.gamma()
    days = per.eval_days[:EVAL_DAYS]
    hold = {c: [] for c in CCY}
    c_tier, c_share = flow.client_universe()
    n_clients = c_tier.size
    sums, weights = np.zeros(n_clients), np.zeros(n_clients)
    for d in days:
        market = per.market(d)
        cal = per.calibration(d)
        mu, k_tier = per.mu(d, cal)
        pol = desk.policies(cal, gamma=gamma, mu=mu)[4]
        st = flow.stream_clients(int(d.strftime("%Y%m%d")) * 10 + 7, market, desk.LAT, cal.pair_scale)
        res = desk.simulate(market, cal, st, pol)
        for i, c in enumerate(CCY):
            m = efold_minutes(res["snap_q"][:, i])
            if m is not None:
                hold[c].append(m)
        f = res["status"] == 1
        h = int(desk.AS_HORIZON * 1000 / desk.STEP_MS)
        x, p, s, z, cl = res["exec_row"][f], st["pair"][f], st["side"][f], st["z"][f], st["client"][f]
        move = s * (desk.mid_at(market, x + h, p) / desk.mid_at(market, x, p) - 1) * 1e4 / \
            (cal.pair_vol[p] * np.sqrt(desk.AS_HORIZON))
        np.add.at(sums, cl, z * move)
        np.add.at(weights, cl, z)
    k_prior = np.clip(np.array(k_tier), 0, None)[c_tier]
    w0 = desk.Policy.__dataclass_fields__["w0"].default
    posterior = (w0 * k_prior + sums) / (w0 + weights)
    tier_share = np.array([t.get("informed", 1.0) for t in flow.TIERS])[c_tier]
    informed_tiers = [i for i, t in enumerate(flow.TIERS) if t.get("informed", 0) > 0 and i != flow.LA]
    sel = np.isin(c_tier, informed_tiers)
    label = c_share > tier_share
    out = dict(days=[d.isoformat() for d in days], gamma=gamma,
               holding_minutes={c: (float(np.median(v)) if v else None) for c, v in hold.items()},
               butz_oomen_minutes=BUTZ_OOMEN_MIN,
               toxicity_auc=auc(posterior[sel], label[sel]),
               toxicity_rank_corr=float(np.corrcoef(np.argsort(np.argsort(posterior[sel])),
                                                     np.argsort(np.argsort(c_share[sel])))[0, 1]),
               clients_scored=int(sel.sum()), notional_per_client_usd_m=float(np.median(weights[sel])))
    path = ROOT / "results" / "full" / "acceptance_m5_m7.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
