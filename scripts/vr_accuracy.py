"""M8 in full, checks on the desk (python scripts/vr_accuracy.py), on the first evaluation day's calibration:
(1) F8's runs of that day reproduce bit for bit with the current simulator; (2) the error of the first- and
second-order rules against the full Riccati flow (RK4) for bursts of the Hawkes tiers; (3) the size of the
covariance correction (arXiv:2608.02002, eq. 38). Writes results/full/f8b_accuracy.json."""
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from g10desk import desk, flow, harness, vr
from g10desk.universe import PAIRS

FULL = ROOT / "results" / "full"
per = harness.Period(dt.date(2026, 4, 1), dt.date(2026, 6, 30), FULL / "f8-volterra-riccati", world=desk.NEUTRAL,
                     stats_cache=FULL / "apr-jun" / "cache")
d = per.eval_days[0]
cal = per.calibration(d)
mu, _ = per.mu(d, cal)
gamma = per.gamma()

# (1) F8 reproduction
old = pd.read_parquet(FULL / "f8-volterra-riccati" / "cache" / f"runs_{d}.parquet")
market = per.market(d)
same = True
for seed in harness.seeds_for(d):
    st = flow.stream(seed, market, desk.LAT, cal.pair_scale)
    for pol in harness.policies_f8(per, d, cal, mu):
        s = desk.summarise(cal, st, desk.simulate(market, cal, st, pol, desk.NEUTRAL))
        o = old[(old.seed == seed) & (old.policy == pol.name)].iloc[0]
        for k in ("total", "spread", "inventory", "hedge_spread", "internalisation", "risk_1h"):
            if float(s[k]) != float(o[k]):
                same = False
                print("DIFF", seed, pol.name, k, s[k], o[k])
print("F8 day-1 reproduction bit for bit:", same)

# (2) accuracy on the desk's calibration
tiers = flow.TIERS
belief = flow.NOMINAL_TIERS
hawkes = np.array(["rate" in t for t in belief])
decay = np.array([t["decay"] if "rate" in t else 0.0 for t in belief])
branch = np.array([t["branching"] if "rate" in t else 0.0 for t in belief])
rate = np.array([t["rate"] if "rate" in t else 0.0 for t in belief])
kappa = decay * (1 - branch)
base = flow.classes(cal.pair_scale, cal.la_rate, mu)
tier_of = np.repeat(np.arange(len(tiers)), [2 * len(PAIRS) * len(t["sizes"]) for t in tiers])
p = vr.pieces(base, tier_of, len(tiers), cal.eta, cal.sigma, gamma)
w, v = vr.linear_response(p, kappa)
w[~hawkes], v[~hawkes] = 0.0, 0.0
w2, v2 = vr.quadratic_response(p, kappa, w, v)
kk = np.where(hawkes, kappa, 1.0)                    # RK4 needs kappa > 0 for the horizon; tiers without memory sit at 1
nodes = vr.grid(kk, p["omega"], ratio_max=10.0)
args = (p["m_t"], p["c1_t"], p["t_t"], p["n_inv"], p["h"], p["a_u"], p["b_u"])
m_bar = p["n_inv"] + p["m_t"].sum(0)
report = dict(day=str(d), f8_day1_bit_identical=same,
              flow_share_of_M=float(np.trace(p["m_t"].sum(0)) / np.trace(m_bar)),
              relaxation_rates_per_s=np.sort(np.linalg.eigvals(p["a_u"] @ m_bar).real).tolist())
hf = [t.get("name") for t in belief].index("hedge funds")
for label, ratio in (("hedge funds x3", np.where(np.arange(len(tiers)) == hf, 3.0, 1.0)),
                     ("all memory tiers x5", np.where(hawkes, 5.0, 1.0)),
                     ("all memory tiers x10", np.where(hawkes, 10.0, 1.0))):
    a_ex, b_ex = vr.coeffs(ratio, kk, nodes, *args)
    eps = ratio - 1.0
    a_l = p["a_u"] + np.einsum("t,tij->ij", eps, w)
    b_l = p["b_u"] + np.einsum("t,ti->i", eps, v)
    a_q = a_l + np.einsum("t,s,tsij->ij", eps, eps, w2)
    b_q = b_l + np.einsum("t,s,tsi->i", eps, eps, v2)
    da, db = np.abs(a_ex - p["a_u"]).max(), np.abs(b_ex - p["b_u"]).max()
    report[label] = dict(response_A_rel=float(da / np.abs(p["a_u"]).max()),
                         linear_err_A=float(np.abs(a_l - a_ex).max() / da),
                         quadratic_err_A=float(np.abs(a_q - a_ex).max() / da),
                         linear_err_B=float(np.abs(b_l - b_ex).max() / db),
                         quadratic_err_B=float(np.abs(b_q - b_ex).max() / db))
    print(label, report[label])

# (3) covariance correction
jump = np.where(hawkes, branch * decay / np.where(hawkes, rate, 1.0), 0.0)
na0, na1, nb0, nb1 = vr.noise_correction(p, kappa, w, v, jump, rate)
mem = np.flatnonzero(hawkes)
report["noise"] = dict(A_const_rel=float(np.abs(na0.sum(0)).max() / np.abs(p["a_u"]).max()),
                       B_const_rel=float(np.abs(nb0.sum(0)).max() / np.abs(p["b_u"]).max()),
                       A_affine_vs_W=float(max(np.abs(na1[t]).max() / np.abs(w[t]).max() for t in mem)),
                       B_affine_vs_V=float(max(np.abs(nb1[t]).max() / np.abs(v[t]).max() for t in mem)))
print("noise", report["noise"])
(FULL / "f8b_accuracy.json").write_text(json.dumps(report, indent=1))
