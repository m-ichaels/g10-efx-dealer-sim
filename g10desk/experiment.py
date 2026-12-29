"""Prototype experiment: one real FX session (Dukascopy ticks, 28 Oct 2026, 12:00-20:00 UTC), six simulated client
tiers, and the desk's policies compared on the same client streams (common random numbers).

Calibration uses 12:00-14:00 only: the covariance of currency returns, the pairs' spreads, the latency-arbitrage
request rate and each tier's adverse selection (from markouts of fills on separate calibration seeds). Every policy is
then evaluated on 14:00-20:00, which holds the 16:00 London fix and the FOMC statement at 18:00, on the same 50
simulated client streams. Client flow is simulated: no P&L figure here is a measurement.
"""
import contextlib
import dataclasses
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np

from g10desk import flow, theory
from g10desk.market import CCY, PAIR_BASE, PAIR_QUOTE, Window
from g10desk.sim import run
from g10desk.universe import PAIRS

DAY, H0, H1 = dt.date(2026, 10, 28), 12, 19
STEP_MS, LAT, HOLD, HEDGE_EVERY, SNAP_EVERY = 100, 1, 1, 10, 100     # rows of 100 ms
CAL_ROWS = 2 * 36_000                                                # 12:00-14:00
TOL = 0.3                       # last-look tolerance, bp in EURUSD-spread units (scaled by each pair's spread)
ETA0 = 0.01                     # temporary-impact coefficient for EUR, money x s / (USD m)^2; scaled by spread
LIMIT = 50.0                    # USD m per currency for the warehouse-to-a-limit rule
GAMMA = 0.1                     # risk aversion, 1 / money
MARKOUT_S = (0.1, 0.5, 1, 5, 10, 30, 60, 120, 300)
AS_HORIZON = 60                 # s, the desk's markout horizon for adverse selection
EVAL_SEEDS = range(50)
CAL_SEEDS = range(1000, 1020)
OUT = Path(__file__).resolve().parents[1] / "results" / "proto"


@dataclasses.dataclass
class Policy:
    name: str
    a: np.ndarray
    b: np.ndarray
    skew: bool
    mode: int                    # 0 optimal hedge rate, 1 flatten past LIMIT, 2 back-to-back
    mu: np.ndarray               # (tiers, pairs) adverse-selection shift, bp
    last_look: bool = True


class Desk:
    """Calibration from the first CAL_ROWS rows of the market window."""

    def __init__(self, market, cal_rows=CAL_ROWS, eta_factor=1.0):
        self.m, self.cal_rows = market, cal_rows
        cal = slice(0, cal_rows)
        hs = np.median(market.half_spread_bp[cal], axis=0)
        self.hs = hs
        self.pair_scale = np.array([(hs[b] if b >= 0 else 0) + (hs[q] if q >= 0 else 0)
                                    for b, q in zip(PAIR_BASE, PAIR_QUOTE)]) / hs[0]
        k = 300                                                   # 30 s returns
        v = market.value[cal][::k]
        self.sigma = np.cov((v[1:] / v[:-1] - 1) * 1e4, rowvar=False) / (k * STEP_MS / 1000)
        e = np.zeros((len(PAIRS), 9))
        for j, (b, q) in enumerate(zip(PAIR_BASE, PAIR_QUOTE)):
            if b >= 0:
                e[j, b] += 1
            if q >= 0:
                e[j, q] -= 1
        self.pair_vol = np.sqrt(np.einsum("ji,ik,jk->j", e, self.sigma, e))   # bp per sqrt(s)
        self.eta = ETA0 * eta_factor * hs / hs[0]
        la = [flow.stream(s, market, LAT, self.pair_scale, 0, cal_rows) for s in CAL_SEEDS[:5]]
        dur = cal_rows * STEP_MS / 1000
        self.la_rate = np.mean([np.bincount(st["pair"][st["tier"] == flow.LA], minlength=len(PAIRS)) / dur
                                for st in la], axis=0)
        self.alpha, self.beta = flow.tier_curves(self.pair_scale)
        self.zero_mu = np.zeros((len(flow.TIERS), len(PAIRS)))

    def riccati(self, gamma, diagonal=False, mu=None):
        sigma = np.diag(np.diag(self.sigma)) if diagonal else self.sigma
        return theory.riccati(flow.classes(self.pair_scale, self.la_rate, mu), sigma, self.eta, gamma)

    def policies(self, gamma=GAMMA, mu=None):
        zero = np.zeros((9, 9)), np.zeros(9)
        a_d, b_d = self.riccati(gamma, diagonal=True)
        a_m, b_m = self.riccati(gamma)
        out = [Policy("back-to-back", *zero, False, 2, self.zero_mu),
               Policy("warehouse to a limit", *zero, False, 1, self.zero_mu),
               Policy("single-currency optimal", a_d, b_d, True, 0, self.zero_mu),
               Policy("multi-currency optimal", a_m, b_m, True, 0, self.zero_mu)]
        if mu is not None:
            a_s, b_s = self.riccati(gamma, mu=mu)
            out += [Policy("multi-currency + tier adverse selection", a_s, b_s, True, 0, mu),
                    Policy("multi-currency + tier adverse selection, no last look", a_s, b_s, True, 0, mu, False)]
        return out

    def events(self, st, pol):
        t, p = st["tier"], st["pair"]
        la = flow.TIERS[flow.LA]
        is_la = t == flow.LA
        alpha_d, beta_d = self.alpha[t, p], self.beta[t, p]
        esp = np.array([tier["channel"] == "ESP" for tier in flow.TIERS])[t]
        return dict(alpha_d=alpha_d, beta_d=beta_d,
                    alpha_t=np.where(is_la, la["sharpness"] * la["cost"], alpha_d),
                    beta_t=np.where(is_la, la["sharpness"] / self.pair_scale[p], beta_d),
                    mu=pol.mu[t, p], ll=esp & pol.last_look, tol=TOL * self.pair_scale[p])

    def simulate(self, st, pol, start, stop=None):
        ev = self.events(st, pol)
        value, psi = self.m.value[start:stop], self.m.half_spread_bp[start:stop]
        res = run(value, psi, st["row"] - start, st["pair"], st["side"], st["z"], st["u"], ev["alpha_d"],
                  ev["beta_d"], ev["alpha_t"], ev["beta_t"], ev["mu"], ev["ll"], ev["tol"], PAIR_BASE, PAIR_QUOTE,
                  pol.a, pol.b, self.eta, pol.skew, pol.mode, LIMIT, HEDGE_EVERY, LAT, HOLD, STEP_MS / 1000,
                  SNAP_EVERY)
        keys = ("status", "delta", "exec_row", "pnl", "snap_q", "snap_pnl", "spread", "inventory", "hedge_spread",
                "hedge_impact", "hedge_volume", "q_end")
        out = dict(zip(keys, res))
        out["exec_row"] = np.where(out["exec_row"] >= 0, out["exec_row"] + start, -1)
        return out

    def mid_at(self, rows, pairs):
        rows = np.clip(rows, 0, len(self.m.t_ms) - 1)
        b, q = PAIR_BASE[pairs], PAIR_QUOTE[pairs]
        vb = np.where(b >= 0, self.m.value[rows, np.maximum(b, 0)], 1.0)
        vq = np.where(q >= 0, self.m.value[rows, np.maximum(q, 0)], 1.0)
        return vb / vq

    def markouts(self, st, res, horizons=MARKOUT_S):
        """Desk P&L per unit of each fill (bp), spread included, at each horizon after the fill."""
        f = res["status"] == 1
        x, p, s = res["exec_row"][f], st["pair"][f], st["side"][f]
        m0 = self.mid_at(x, p)
        spread_bp = res["pnl"][f] / st["z"][f]
        return f, np.stack([spread_bp - s * (self.mid_at(x + int(h * 1000 / STEP_MS), p) / m0 - 1) * 1e4
                            for h in horizons], axis=1)

    def estimate_adverse_selection(self, pol):
        """Each tier's adverse move at AS_HORIZON on fills, in units of pair volatility x sqrt(horizon), from the
        calibration rows on CAL_SEEDS; returned as mu (tiers, pairs) in bp."""
        h = int(AS_HORIZON * 1000 / STEP_MS)
        num = np.zeros(len(flow.TIERS))
        den = np.zeros(len(flow.TIERS))
        for seed in CAL_SEEDS:
            st = flow.stream(seed, self.m, LAT, self.pair_scale, 0, self.cal_rows - h)
            res = self.simulate(st, pol, 0, self.cal_rows)
            f = res["status"] == 1
            x, p, s, z = res["exec_row"][f], st["pair"][f], st["side"][f], st["z"][f]
            move = s * (self.mid_at(x + h, p) / self.mid_at(x, p) - 1) * 1e4 / (self.pair_vol[p] * np.sqrt(AS_HORIZON))
            np.add.at(num, st["tier"][f], move * z)
            np.add.at(den, st["tier"][f], z)
        k = num / np.maximum(den, 1e-12)
        return np.clip(k, 0, None)[:, None] * self.pair_vol[None, :] * np.sqrt(AS_HORIZON), k


def summarise(desk, st, res):
    f = res["status"] == 1
    legs = (PAIR_BASE[st["pair"]] >= 0).astype(int) + (PAIR_QUOTE[st["pair"]] >= 0)
    risk_volume = np.sum(st["z"][f] * legs[f])
    q = res["snap_q"]
    risk_1h = np.sqrt(np.maximum(np.einsum("ti,ij,tj->t", q, desk.sigma, q), 0) * 3600)
    total = res["spread"] + res["inventory"] - res["hedge_spread"] - res["hedge_impact"]
    tiers = len(flow.TIERS)
    hour_start = res["snap_pnl"].sum(axis=1)[::36_000 // SNAP_EVERY]
    return dict(total=total, spread=res["spread"], inventory=res["inventory"], hedge_spread=-res["hedge_spread"],
                hourly=np.diff(np.append(hour_start, total)),
                hedge_impact=-res["hedge_impact"], client_volume=np.sum(st["z"][f]), hedge_volume=res["hedge_volume"],
                internalisation=1 - res["hedge_volume"] / max(risk_volume, 1e-12), risk_1h=float(np.mean(risk_1h)),
                fills=np.bincount(st["tier"][f], minlength=tiers), requests=np.bincount(st["tier"], minlength=tiers),
                rejects=np.bincount(st["tier"][res["status"] == 2], minlength=tiers),
                reject_pnl=np.bincount(st["tier"][res["status"] == 2], weights=res["pnl"][res["status"] == 2],
                                       minlength=tiers),
                spread_by_tier=np.bincount(st["tier"][f], weights=res["pnl"][f], minlength=tiers),
                volume_by_tier=np.bincount(st["tier"][f], weights=st["z"][f], minlength=tiers))


def paired(x, y):
    d = np.asarray(x) - np.asarray(y)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size))


# each variant moves one group of illustrative flow parameters (or the hedge-impact coefficient) and recalibrates the
# desk under it; the comparisons are then rerun on fresh common streams
VARIANTS = (("informed shares x0.5", "informed", 0.5), ("informed shares x1.5", "informed", 1.5),
            ("hit ratios x0.5", "hit", 0.5), ("hit ratios x1.5", "hit", 1.5),
            ("arrival rates x0.5", "rate", 0.5), ("arrival rates x2", "rate", 2.0),
            ("latency-arbitrage firing x0.5", "fire", 0.5), ("latency-arbitrage firing x1.5", "fire", 1.5),
            ("hedge impact x0.5", "eta", 0.5), ("hedge impact x2", "eta", 2.0))


@contextlib.contextmanager
def tiers_scaled(key, factor):
    saved = flow.TIERS
    tiers = []
    for tier in saved:
        tier = dict(tier)
        if key in tier:
            tier[key] = min(tier[key] * factor, 0.95) if key in ("informed", "hit", "fire") else tier[key] * factor
        tiers.append(tier)
    flow.TIERS = tuple(tiers)
    try:
        yield
    finally:
        flow.TIERS = saved


def sensitivity(market, cal_rows, n_seeds):
    out = []
    for label, key, factor in VARIANTS:
        with tiers_scaled(key, factor):
            desk = Desk(market, cal_rows, eta_factor=factor if key == "eta" else 1.0)
            mu, _ = desk.estimate_adverse_selection(desk.policies()[3])
            pols = {p.name: p for p in desk.policies(mu=mu)[2:]}
            tot = {name: [] for name in pols}
            for s in range(n_seeds):
                st = flow.stream(10_000 + s, market, LAT, desk.pair_scale, cal_rows)
                for name, pol in pols.items():
                    res = desk.simulate(st, pol, cal_rows)
                    tot[name].append(res["spread"] + res["inventory"] - res["hedge_spread"] - res["hedge_impact"])
        m, sg = tot["multi-currency optimal"], tot["single-currency optimal"]
        a, n = tot["multi-currency + tier adverse selection"], tot["multi-currency + tier adverse selection, no last look"]
        out.append(dict(variant=label, multi=float(np.mean(m)), multi_vs_single=paired(m, sg),
                        as_vs_multi=paired(a, m), last_look=paired(a, n)))
    return out


def hour_vol(market, cal_rows):
    """Mean over the nine currencies of the standard deviation of 1-minute returns (bp), per hour after cal_rows."""
    out = []
    for h in range((len(market.t_ms) - cal_rows) // 36_000):
        v = market.value[cal_rows + h * 36_000:cal_rows + (h + 1) * 36_000 + 1:600]
        out.append(float(np.std((v[1:] / v[:-1] - 1) * 1e4, axis=0, ddof=1).mean()))
    return out


def main(h1=H1, cal_hours=2, n_seeds=len(EVAL_SEEDS), n_frontier=25, out=OUT, n_sens=20):
    """The prototype of 1 Nov 2026 with its illustrative tiers and pair weights, not the M2
    calibration that is now flow.TIERS."""
    flow.TIERS, flow.PAIR_WEIGHT = flow.TIERS_PROTOTYPE, flow.PAIR_WEIGHT_PROTOTYPE
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    market = Window(DAY, H0, h1, STEP_MS)
    desk = Desk(market, cal_hours * 36_000)
    cal_rows = desk.cal_rows
    base = desk.policies()
    mu, k_tier = desk.estimate_adverse_selection(base[3])
    pols = desk.policies(mu=mu)
    streams = {s: flow.stream(s, market, LAT, desk.pair_scale, cal_rows) for s in EVAL_SEEDS[:n_seeds]}
    runs = {p.name: [] for p in pols}
    marks = {p.name: [] for p in pols}
    replay = None
    for s, st in streams.items():
        for pol in pols:
            res = desk.simulate(st, pol, cal_rows)
            runs[pol.name].append(summarise(desk, st, res))
            f, mk = desk.markouts(st, res)
            marks[pol.name].append((st["tier"][f], st["z"][f], mk))
            if s == 0 and pol.name == "multi-currency + tier adverse selection":
                replay = dict(snap_q=res["snap_q"], snap_pnl=res["snap_pnl"])
                snap_rows = cal_rows + np.arange(len(res["snap_q"])) * SNAP_EVERY
                np.savez_compressed(out / "replay.npz", t_ms=market.t_ms[snap_rows], q=res["snap_q"],
                                    pnl=res["snap_pnl"], pair_mid=market.pair_mid(snap_rows),
                                    req_t_ms=market.t_ms[st["row"]], req_tier=st["tier"], req_pair=st["pair"],
                                    req_side=st["side"], req_z=st["z"], req_informed=st["informed"],
                                    status=res["status"], delta=res["delta"], exec_row=res["exec_row"],
                                    pnl_fill=res["pnl"], a=pol.a, b=pol.b, mu=pol.mu, alpha=desk.alpha,
                                    beta=desk.beta, sigma=desk.sigma, limit=LIMIT)
    frontier = []
    for g in (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0):
        a_d, b_d = desk.riccati(g, diagonal=True)
        a_m, b_m = desk.riccati(g)
        for name, a, b in (("single-currency optimal", a_d, b_d), ("multi-currency optimal", a_m, b_m)):
            pol = Policy(name, a, b, True, 0, desk.zero_mu)
            rows = [summarise(desk, streams[s], desk.simulate(streams[s], pol, cal_rows)) for s in EVAL_SEEDS[:n_frontier]]
            frontier.append(dict(policy=name, gamma=g, total=float(np.mean([r["total"] for r in rows])),
                                 total_sd=float(np.std([r["total"] for r in rows], ddof=1)),
                                 risk_1h=float(np.mean([r["risk_1h"] for r in rows])),
                                 internalisation=float(np.mean([r["internalisation"] for r in rows]))))
    np.savez_compressed(out / "proto_arrays.npz", replay_q=replay["snap_q"], replay_pnl=replay["snap_pnl"],
                        t_ms=market.t_ms[cal_rows::SNAP_EVERY], value=market.value[::SNAP_EVERY],
                        value_t_ms=market.t_ms[::SNAP_EVERY], sigma=desk.sigma, mu=mu, a_multi=pols[3].a,
                        a_single=pols[2].a, b_multi=pols[3].b, eta=desk.eta, hs=desk.hs, pair_scale=desk.pair_scale)
    summary = dict(policies={}, frontier=frontier, k_tier=k_tier.tolist(), tiers=[t["name"] for t in flow.TIERS],
                   n_ticks=dict(zip(CCY, market.n_ticks.tolist())), seconds=time.time() - t0,
                   markout_s=list(MARKOUT_S))
    ref = runs["back-to-back"]
    for name, rows in runs.items():
        agg = {}
        for key in ("total", "spread", "inventory", "hedge_spread", "hedge_impact", "client_volume", "hedge_volume",
                    "internalisation", "risk_1h"):
            vals = np.array([r[key] for r in rows], dtype=float)
            agg[key] = dict(mean=float(vals.mean()), sd=float(vals.std(ddof=1)))
        agg["total_vs_b2b"] = paired([r["total"] for r in rows], [r["total"] for r in ref])
        agg["total_vs_single"] = paired([r["total"] for r in rows], [r["total"] for r in runs["single-currency optimal"]])
        agg["total_vs_multi"] = paired([r["total"] for r in rows], [r["total"] for r in runs["multi-currency optimal"]])
        agg["total_vs_as"] = paired([r["total"] for r in rows],
                                    [r["total"] for r in runs["multi-currency + tier adverse selection"]])
        for key in ("fills", "requests", "rejects", "reject_pnl", "spread_by_tier", "volume_by_tier", "hourly"):
            agg[key] = np.mean([r[key] for r in rows], axis=0).tolist()
        agg["hourly_vs_multi"] = [paired(x, y) for x, y in zip(np.array([r["hourly"] for r in rows]).T,
                                                               np.array([r["hourly"] for r in
                                                                         runs["multi-currency optimal"]]).T)]
        tier, z, mk = (np.concatenate(x) for x in zip(*marks[name]))
        agg["markout_bp"] = [(np.bincount(tier, weights=z * mk[:, j], minlength=len(flow.TIERS))
                              / np.maximum(np.bincount(tier, weights=z, minlength=len(flow.TIERS)), 1e-12)).tolist()
                             for j in range(len(MARKOUT_S))]
        summary["policies"][name] = agg
    summary.update(day=DAY.isoformat(), hours=[H0, h1], cal_hours=cal_hours, n_seeds=n_seeds, gamma=GAMMA,
                   sigma_diag=np.diag(desk.sigma).tolist(), hs=desk.hs.tolist(), la_rate=desk.la_rate.tolist(),
                   hour_vol=hour_vol(market, cal_rows), b_multi=pols[3].b.tolist(),
                   sensitivity=sensitivity(market, cal_rows, n_sens), n_sens=n_sens, n_frontier=n_frontier)
    summary["seconds"] = time.time() - t0
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", type=int, default=H1)
    ap.add_argument("--cal-hours", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=len(EVAL_SEEDS))
    ap.add_argument("--frontier-seeds", type=int, default=25)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--sens-seeds", type=int, default=20)
    a = ap.parse_args()
    main(a.h1, a.cal_hours, a.seeds, a.frontier_seeds, Path(a.out), a.sens_seeds)
