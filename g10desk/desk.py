"""The desk on any market window: per-day market statistics, walk-forward calibration from earlier days, the policy
set, and the simulation, markout and summary functions shared by every comparison.

A calibration is built only from days before the day it is used on: the covariance of 30-second currency returns
(pooled sums), the pairs' median half-spreads, the latency-arbitrage request rate implied by those days' price moves,
and each tier's adverse selection measured on calibration streams (in units of pair volatility x sqrt(horizon)).
"""
import dataclasses

import numpy as np

from g10desk import flow, theory, vr
from g10desk.market import PAIR_BASE, PAIR_QUOTE
from g10desk.sim2 import run2               # equal to sim.run (and the C++ port) under the neutral World below
from g10desk.universe import PAIRS

STEP_MS, LAT, HOLD, HEDGE_EVERY, SNAP_EVERY = 100, 1, 1, 10, 100
TOL, ETA0, LIMIT, GAMMA, AS_HORIZON = 0.3, 0.01, 50.0, 0.1, 60
RET_ROWS = 300                                              # 30-second returns on the 100 ms grid


def set_grid(step_ms=100, lat_ms=100, hold_ms=100):
    """Put the simulation on a grid of step_ms with the desk's price latency and last-look hold given in milliseconds
    (default: the 100 ms grid with one-row latency and hold); every row-counted setting follows: hedging each second,
    snapshots every 10 s, 30-second returns. For the grid-resolution robustness runs (docs/method.md)."""
    global STEP_MS, LAT, HOLD, HEDGE_EVERY, SNAP_EVERY, RET_ROWS, ROWS_PER_MINUTE
    for x, name in ((lat_ms, "latency"), (hold_ms, "hold"), (1000, "hedge interval"), (30_000, "return interval")):
        if x % step_ms:
            raise ValueError(f"the {name} ({x} ms) is not a whole number of {step_ms} ms rows")
    STEP_MS = step_ms
    LAT, HOLD = lat_ms // step_ms, hold_ms // step_ms
    HEDGE_EVERY, SNAP_EVERY, RET_ROWS = 1000 // step_ms, 10_000 // step_ms, 30_000 // step_ms
    ROWS_PER_MINUTE = 60_000 // step_ms
E_PAIR = np.zeros((len(PAIRS), 9))
for _j, (_b, _q) in enumerate(zip(PAIR_BASE, PAIR_QUOTE)):
    if _b >= 0:
        E_PAIR[_j, _b] += 1
    if _q >= 0:
        E_PAIR[_j, _q] -= 1


@dataclasses.dataclass
class DayStats:
    day: object
    n: int                       # 30-second returns
    s: np.ndarray                # sum of returns (bp), (9,)
    ss: np.ndarray               # sum of outer products, (9, 9)
    hs: np.ndarray               # median half-spread (bp) per USD pair
    la_onsets: np.ndarray        # moves above the latency-arbitrage threshold within the desk latency, per pair
    seconds: float


def day_stats(market):
    v = market.value[::RET_ROWS]
    r = (v[1:] / v[:-1] - 1) * 1e4
    hs = np.median(market.half_spread_bp, axis=0)
    scale = pair_scale_from(hs)
    mids = market.pair_mid()
    move = (mids[LAT:] / mids[:-LAT] - 1) * 1e4 / scale
    fired = np.abs(move) > flow.TIERS[flow.LA]["threshold"]
    onset = fired & ~np.vstack([np.zeros((1, fired.shape[1]), bool), fired[:-1]])
    return DayStats(market.day, len(r), r.sum(axis=0), r.T @ r, hs, onset.sum(axis=0),
                    len(market.t_ms) * market.step_ms / 1000)


def pair_scale_from(hs):
    return np.array([(hs[b] if b >= 0 else 0) + (hs[q] if q >= 0 else 0) for b, q in zip(PAIR_BASE, PAIR_QUOTE)]) / hs[0]


@dataclasses.dataclass
class Calibration:
    sigma: np.ndarray
    hs: np.ndarray
    pair_scale: np.ndarray
    pair_vol: np.ndarray
    eta: np.ndarray
    la_rate: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    days: tuple


def calibrate(stats, eta_factor=1.0):
    """Calibration from a list of DayStats (the days before the one it is used on)."""
    n = sum(st.n for st in stats)
    s = sum(st.s for st in stats)
    ss = sum(st.ss for st in stats)
    sigma = (ss - np.outer(s, s) / n) / (n - 1) / (RET_ROWS * STEP_MS / 1000)
    hs = np.median(np.array([st.hs for st in stats]), axis=0)
    scale = pair_scale_from(hs)
    la_rate = (sum(st.la_onsets for st in stats) * flow.TIERS[flow.LA]["fire"]) / sum(st.seconds for st in stats)
    alpha, beta = flow.tier_curves(scale)
    pair_vol = np.sqrt(np.einsum("ji,ik,jk->j", E_PAIR, sigma, E_PAIR))
    return Calibration(sigma, hs, scale, pair_vol, ETA0 * eta_factor * hs / hs[0], la_rate, alpha, beta,
                       tuple(st.day for st in stats))


@dataclasses.dataclass
class World:
    """The simulated environment beyond the market data: impact of the desk's own hedging (Obizhaeva-Wang; kappa0 in
    bp per USD m for EUR, scaled by each currency's spread like eta) and the clients' reputation feedback. The default
    is neutral: no displacement, no feedback, the prototype's world."""
    kappa0: float = 0.0
    rho_t: float = 0.0
    theta_p: float = 0.0
    rep_rho: float = 0.0
    rep_g: float = 0.0
    rfq_gate: bool = False       # M11: RFQ flow gated by the desk's win-ratio score (arXiv:2607.11328, Table 1)
    readers: float = 0.0         # M9: reader sensitivity of `reader_tier` (fxmm's rho); 0: no readers
    reader_tier: int = 2         # hedge funds
    reader_q: float = 20.0       # USD m: readers scale the skew by the desk's own slope at this inventory (fxmm's Q)


NEUTRAL = World()
GATE_GMIN, GATE_UPS, GATE_ALPHA, GATE_MID = 0.1, 60.0, 0.001, 0.8


def world_gate(world):
    """Per-tier win-ratio gate arrays (wr_alpha, wr_gmin, wr_ups, wr_r0, wr_init): arXiv:2607.11328's tier-A gate
    (G_min 0.1, steepness 60, score memory 0.001 a request) on the RFQ tiers, its midpoint at 0.8 of the tier's
    natural hit ratio (the paper's midpoint sits just below its tier's) and the score starting at that ratio."""
    n = len(flow.TIERS)
    if not world.rfq_gate:
        return (np.zeros(n),) * 5
    rfq = np.array([t["channel"] == "RFQ" for t in flow.TIERS])
    hit = np.array([t.get("hit", 0.0) for t in flow.TIERS])
    return (np.where(rfq, GATE_ALPHA, 0.0), np.full(n, GATE_GMIN), np.full(n, GATE_UPS), GATE_MID * hit, hit.copy())
_NT = 6
_NO_MEMORY = (False, np.zeros(_NT), np.zeros(_NT), np.zeros(_NT), np.zeros(_NT), np.zeros((2, 9, 9)), np.zeros((2, 9)),
              np.array([0.0, 1.0]))


@dataclasses.dataclass
class Policy:
    name: str
    a: np.ndarray
    b: np.ndarray
    skew: bool
    mode: int                    # 0 optimal hedge, 1 flatten past LIMIT, 2 back-to-back, 3 scheduled
    mu: np.ndarray               # (tiers, pairs) adverse-selection shift, bp
    last_look: bool = True
    ll_mode: int = 1             # 1 symmetric reject, 2 fair protocol (arXiv:2603.07752)
    tol: float = TOL             # last-look tolerance, bp in EURUSD-spread units
    tol_by_tier: np.ndarray = None
    b0: np.ndarray = None        # transient-impact terms of arXiv:2601.13421 (impact_terms); None: impact-blind
    keff: np.ndarray = None
    learn: bool = False          # price with each client's posterior adverse move (needs a client stream)
    ext_gate: bool = False       # hedge at once the fills of clients whose expected adverse move exceeds the half-spread
    k_prior: np.ndarray = None   # per client prior of the normalised adverse move (the tier estimate)
    w0: float = 50.0             # prior weight, USD m of fills
    memory: tuple = None         # M8: (True, decay, branch, mu0, weight, a_grid, b_grid, x_grid) from memory_policy
    hr_kappa: np.ndarray = None  # M11: hit-ratio targeting per tier, bp per unit of win-ratio gap
    hr_target: np.ndarray = None
    sig_k: np.ndarray = None     # M9b: (A M)^-1 when the desk reads its own fills as a signal (signal_policy)
    flat: np.ndarray = None      # M9: per tier, show a ladder without the inventory term (bool); None: none flat
    vr_w: np.ndarray = None      # M8 in full: the Volterra-Riccati rule's responses (vr.linear_response); None: off
    vr_v: np.ndarray = None
    vr_w2: np.ndarray = None     # its second-order terms (vr.quadratic_response); None: first order only
    vr_v2: np.ndarray = None
    vr_mode: int = 1             # 1 pre-request forecast (eq. 32), 2 state feedback (eqs. 42, 44)
    ab: tuple = None             # F1: (A (n, d, d), B (n, d), rows per slot), coefficients through the day; None: static
    nv: tuple = None             # F6: per-currency value and speed tables (numerical_impact_policies); None: off
    ll: tuple = None             # F5: (reputation value (tiers, n_r), latency-mark mean and s.d. (tiers, pairs), bp)
    br: tuple = None             # F9, F7: filtered-flow hedging (c_S, c_q, c_0 (n_hedges, d), gain, decay, drift (d,),
                                 # weight per tier); None: off
    rl: dict = None              # F11: dict(par, greedy, log, seed) for the Hawkes-Structured Network; None: off
    micro: bool = False          # quote around the micro-price (the stream's "micro_bp", bp from the mid)
    lq: tuple = None             # the multi-currency impact-aware rule: (qx, h, cq, cx, c0) of impact_lq.controls; None: off
    ro: tuple = None             # the risk layer: (keep, var_row, vcap, dd, dmult, ev (rows,), cap, b_a) of
                                 # overlay.overlay_policy; None: off


def riccati(cal, gamma, diagonal=False, mu=None):
    sigma = np.diag(np.diag(cal.sigma)) if diagonal else cal.sigma
    return theory.riccati(flow.classes(cal.pair_scale, cal.la_rate, mu), sigma, cal.eta, gamma)


def policies(cal, gamma=GAMMA, mu=None):
    zero_mu = np.zeros((len(flow.TIERS), len(PAIRS)))
    zero = np.zeros((9, 9)), np.zeros(9)
    a_d, b_d = riccati(cal, gamma, diagonal=True)
    a_m, b_m = riccati(cal, gamma)
    out = [Policy("back-to-back", *zero, False, 2, zero_mu),
           Policy("warehouse to a limit", *zero, False, 1, zero_mu),
           Policy("single-currency optimal", a_d, b_d, True, 0, zero_mu),
           Policy("multi-currency optimal", a_m, b_m, True, 0, zero_mu)]
    if mu is not None:
        a_s, b_s = riccati(cal, gamma, mu=mu)
        out += [Policy("multi-currency + tier adverse selection", a_s, b_s, True, 0, mu),
                Policy("multi-currency + tier adverse selection, no last look", a_s, b_s, True, 0, mu, False)]
    return out


def seasonal_policies(cal, cov5, gamma, which=("single", "multi")):
    """F1: the single- and multi-currency rules under the seasonal covariance forecast cov5 (168 five-minute intervals,
    g10desk/seasonal.py), each with the time-dependent Riccati coefficients of its covariance (diagonal for the
    single-currency rule) every 10 s, interpolated row by row."""
    from g10desk import seasonal
    rows = int(round(seasonal.STORE * 1000 / STEP_MS))
    zero_mu = np.zeros((len(flow.TIERS), len(PAIRS)))
    out = []
    for key, name, cov in (("single", "single-currency optimal, seasonal covariance", cov5 * np.eye(9)[None]),
                           ("multi", "multi-currency optimal, seasonal covariance", cov5)):
        if key in which:
            a_t, b_t = seasonal.day_coefficients(cal, cov, gamma)
            out.append(Policy(name, a_t[0], b_t[0], True, 0, zero_mu, ab=(a_t, b_t, rows)))
    return out


def numerical_impact_policies(cal, world, gamma=GAMMA, mu=None, cache=None, which=("blind", "aware")):
    """F6: arXiv:2601.13421's HJB solved numerically per currency (g10desk/impact_hjb.py) with C3's adverse selection
    in the quotes; aware of the world's transient impact (k, beta) and blind to it (k = 0). Both price the hedge's
    book-walking cost (kappa v^2 / 2 a one-second hedge, so eta + kappa / 2), as the first family's impact-blind rule
    does. The simulator quotes from the value tables and hedges at the tabulated speeds. `cache`: an .npz path for
    the tables."""
    from pathlib import Path
    from g10desk import impact_hjb
    kappa = world.kappa0 * cal.hs / cal.hs[0]
    kinds = [kd for kd in ("blind", "aware") if kd in which]
    names = [{"blind": "impact-blind, numerical HJB",
              "aware": "impact-aware, numerical HJB (arXiv:2601.13421, eq. 11)"}[kd] for kd in kinds]
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        packs = [tuple(z[f"{kd}_{key}"] for key in ("v", "u", "q0", "dq", "x0", "dx", "nx")) for kd in kinds]
    else:
        classes = flow.classes(cal.pair_scale, cal.la_rate, mu)
        dt_h = HEDGE_EVERY * STEP_MS / 1000
        packs = []
        for k in [np.zeros(9) if kd == "blind" else kappa for kd in kinds]:
            sols = impact_hjb.solve_desk(classes, cal.sigma, cal.eta + kappa / 2 * dt_h, cal.hs, gamma, k,
                                         world.rho_t, np.where(k > 0, k * 200.0, 1.0))
            nxm = max(s["v"].shape[1] for s in sols)
            v = np.zeros((9, sols[0]["v"].shape[0], nxm))
            u = np.zeros_like(v)
            for i, s in enumerate(sols):
                v[i, :, :s["v"].shape[1]] = s["v"]
                u[i, :, :s["v"].shape[1]] = s["speed"]
            x0 = np.array([s["x"][0] for s in sols])
            dx = np.array([s["x"][1] - s["x"][0] if s["x"].size > 1 else 1.0 for s in sols])
            nx = np.array([s["x"].size for s in sols], np.int64)
            packs.append((v, u, float(sols[0]["q"][0]), float(sols[0]["q"][1] - sols[0]["q"][0]), x0, dx, nx))
        if cache is not None:
            np.savez(cache, **{f"{kd}_{key}": val for kd, pk in zip(kinds, packs)
                               for key, val in zip(("v", "u", "q0", "dq", "x0", "dx", "nx"), pk)})
    mu = np.zeros((len(flow.TIERS), len(PAIRS))) if mu is None else mu
    a, b = riccati(cal, gamma, mu=mu)
    return [Policy(name, a, b, True, 0, mu, nv=pk) for name, pk in zip(names, packs)]


def latency_mark_sums(market, cal, pol, seed, world, stream_fn=None):
    """F5: per (tier, pair), the count, sum and sum of squares of the sign-adjusted move over the last-look hold
    (bp, positive in the desk's favour) of every hit request with last look, on one calibration stream run with the
    fair protocol and no tolerance, so that every request is accepted and the move is its P&L per unit less its
    quoted markup."""
    st = (flow.stream if stream_fn is None else stream_fn)(seed, market, LAT, cal.pair_scale)
    probe = dataclasses.replace(pol, last_look=True, ll_mode=2, tol=1e9, tol_by_tier=None, ll=None)
    res = simulate(market, cal, st, probe, world)
    sel = (res["status"] == 1) & events(cal, st, probe)["ll"]
    y = res["pnl"][sel] / st["z"][sel] - res["delta"][sel]
    idx = (st["tier"][sel], st["pair"][sel])
    shape = (len(flow.TIERS), len(PAIRS))
    n, s1, s2 = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    np.add.at(n, idx, 1.0)
    np.add.at(s1, idx, y)
    np.add.at(s2, idx, y * y)
    return n, s1, s2


def latency_marks(cal, n, s1, s2, min_n=50):
    """(mean, s.d.) of the latency mark per (tier, pair), bp: the pair's own estimate from at least min_n requests,
    else the tier's estimate pooled across pairs in units of each pair's volatility."""
    pv = cal.pair_vol[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s1 / n
        sd = np.sqrt(np.maximum(s2 / n - m * m, 0.0))
        nt = n.sum(axis=1, keepdims=True)
        mt = (s1 / pv).sum(axis=1, keepdims=True) / nt
        sdt = np.sqrt(np.maximum((s2 / pv ** 2).sum(axis=1, keepdims=True) / nt - mt * mt, 0.0))
    own = n >= min_n
    m = np.where(own, m, mt * pv)
    sd = np.where(own, sd, sdt * pv)
    return np.nan_to_num(m), np.maximum(np.nan_to_num(sd), 1e-3)


def fair_hjb_policy(base, cal, mu, marks, rep_rho, rep_g,
                    name="fair last look, quote and tolerance from the HJB (arXiv:2603.07752)"):
    """F5: C3's rule with the fair protocol, each last-look request quoted and given its tolerance by the joint
    optimum of arXiv:2603.07752 (g10desk/lastlook_hjb.py), with each last-look tier's reputation value W(R) solved
    from its classes at their zero-inventory shadow prices (C3's A and B, plus the tier's adverse selection)."""
    from g10desk import lastlook_hjb
    m_tp, nu_tp = marks
    classes = flow.classes(cal.pair_scale, cal.la_rate, mu)
    sizes = [len(t["sizes"]) for t in flow.TIERS]
    tier_of = np.repeat(np.arange(len(flow.TIERS)), [2 * len(PAIRS) * s for s in sizes])
    pair_of = np.concatenate([np.repeat(np.arange(len(PAIRS)), 2 * s) for s in sizes])
    v, z = classes["v"], classes["z"]
    pbar = (np.einsum("ki,ij,kj->k", v, base.a, v) + v @ base.b) / z + classes["mu"]
    w = np.zeros((len(flow.TIERS), lastlook_hjb.N_R))
    for t, tier in enumerate(flow.TIERS):
        if tier["channel"] != "ESP":
            continue
        sel = tier_of == t
        k = pair_of[sel]
        w[t], _, _ = lastlook_hjb.reputation_value(classes["lam"][sel], classes["alpha"][sel], classes["beta"][sel],
                                                   pbar[sel], z[sel], m_tp[t, k], nu_tp[t, k], rep_rho, rep_g)
    return Policy(name, base.a, base.b, True, 0, mu, True, 2, TOL, ll=(w, m_tp, nu_tp))


def broker_parameters(cal, gamma):
    """F9: arXiv:2401.05257's constants for each currency's desk (one asset each, as in the paper).
    The broker's own: eta^B the desk's hedging cost eta_i, phi^B = gamma sigma_ii / 2 its running inventory penalty,
    no terminal penalty and no permanent impact (the neutral world). The clients: the desk's informed flow, the
    informed share of each tier's requests, latency arbitrage excluded (its edge is a stale quote, not a signal); they
    carry no inventory penalties (abar = phibar = 0: the simulated informed clients trade fixed sizes on the sign of
    the move over their horizon). k^alpha is the informed-volume-weighted inverse horizon. eta^I, the clients' cost per
    unit rate, is set so that the model's informed speed, E|nubar| = E|alpha| / (2 eta^I k^alpha) (g^a = 1 / (2 eta^I
    k^alpha) at stationarity with abar = phibar = 0), equals the desk's expected informed volume a second, with
    E|alpha| = sigma_i sqrt(2 / (pi H)) the mean absolute drift over the horizon H = 1 / k^alpha.
    Returns dict of arrays (9,) and the informed weight per tier."""
    tiers = flow.NOMINAL_TIERS
    weight = np.array([0.0 if j == flow.LA else t.get("informed", 0.0) for j, t in enumerate(tiers)])
    classes = flow.classes(cal.pair_scale, cal.la_rate, None)
    sizes = [len(t["sizes"]) for t in tiers]
    tier_of = np.repeat(np.arange(len(tiers)), [2 * len(PAIRS) * s for s in sizes])
    hit = np.array([t.get("hit", 0.5) for t in tiers])[tier_of]
    horizon = np.array([float(t.get("horizon", 60)) for t in tiers])[tier_of]
    vol = classes["lam"][:, None] * hit[:, None] * np.abs(classes["v"]) * weight[tier_of][:, None]   # (k, 9), M/s
    e_nu = vol.sum(axis=0)
    k_alpha = (vol / horizon[:, None]).sum(axis=0) / np.maximum(e_nu, 1e-300)
    sigma = np.sqrt(np.diag(cal.sigma))
    e_alpha = sigma * np.sqrt(2.0 / (np.pi / k_alpha))
    eta_i = e_alpha / (2.0 * k_alpha * np.maximum(e_nu, 1e-300))
    zero = np.zeros(9)
    return dict(k_alpha=k_alpha, b=zero, eta_i=eta_i, eta_b=np.asarray(cal.eta, float), a_bar=zero, phi_bar=zero,
                a_b=zero, phi_b=gamma / 2 * np.diag(cal.sigma)), weight


def broker_filter(cal, prm, weight):
    """F9: the stationary Kalman-Bucy filter of each currency's signal alpha (bp a second) from the desk's
    informed-weighted client flow y (each fill's leg, the client's purchase of the currency, times its tier's informed
    share). alpha is an Ornstein-Uhlenbeck drift with rate k = k^alpha whose stationary variance is that of the move
    over the horizon H = 1 / k per second, sigma^2 k, so sigma_alpha^2 = 2 k^2 sigma^2. Linearised, an informed
    client's side has mean sqrt(2 / pi) alpha sqrt(H) / sigma, so E[dy | alpha] = c alpha dt with
    c = sum_k lambda_k hit_k |v_ki| w^2 sqrt(2 H / pi) / sigma_i, and dy has variance s^2 dt, s^2 = sum_k lambda_k
    hit_k v_ki^2 w^2 (compound Poisson). The stationary error variance P solves 0 = -2 k P + sigma_alpha^2 -
    P^2 c^2 / s^2; the gain is K = P c / s^2, and the estimate decays at k + K c between fills and moves by K times
    each fill's weighted leg. Returns (gain, decay) (9,)."""
    tiers = flow.NOMINAL_TIERS
    classes = flow.classes(cal.pair_scale, cal.la_rate, None)
    sizes = [len(t["sizes"]) for t in tiers]
    tier_of = np.repeat(np.arange(len(tiers)), [2 * len(PAIRS) * s for s in sizes])
    hit = np.array([t.get("hit", 0.5) for t in tiers])[tier_of]
    w2 = (weight ** 2)[tier_of][:, None]
    rate = classes["lam"][:, None] * hit[:, None]
    k = prm["k_alpha"]
    sigma = np.sqrt(np.diag(cal.sigma))
    c = (rate * np.abs(classes["v"]) * w2).sum(axis=0) * np.sqrt(2.0 / (np.pi * k)) / sigma
    s2 = (rate * classes["v"] ** 2 * w2).sum(axis=0)
    sig_a2 = 2.0 * k * k * sigma ** 2
    p = s2 / c ** 2 * (-k + np.sqrt(k * k + sig_a2 * c ** 2 / s2))
    gain = p * c / s2
    return gain, k + gain * c


def broker_policy(cal, gamma=GAMMA, mu=None, name="broker's equilibrium hedging (arXiv:2401.05257)"):
    """F9: C3's quotes, each currency hedged on the one-second grid by the broker's equilibrium rule of
    arXiv:2401.05257 in its signal form (eq. 3.12), nu^B = h^a alpha + h^b Qbar + h^c q (h^b = 0 here: the clients carry
    no inventory penalty), with alpha estimated by broker_filter from the desk's informed-weighted flow: the paper's
    broker observes the mean-field trading speed exactly, the desk sees a finite, noisy flow. Coefficients from the
    paper's six ODEs over the day (g10desk/broker.py)."""
    from g10desk import broker
    prm, weight = broker_parameters(cal, gamma)
    n_h = 14 * 3600                                                             # the window's hedges, one a second
    out = broker.coefficients_batch(float(n_h), 2 * n_h, 2, prm["k_alpha"], prm["b"], prm["eta_i"], prm["eta_b"],
                                    prm["a_bar"], prm["phi_bar"], prm["a_b"], prm["phi_b"])
    gain, decay = broker_filter(cal, prm, weight)
    mu = np.zeros((len(flow.TIERS), len(PAIRS))) if mu is None else mu
    a, b = riccati(cal, gamma, mu=mu)
    # the filter reads the clients' purchases, the negative of the desk's leg changes, weighted by informed share
    return Policy(name, a, b, True, 0, mu, br=(out[:, :, 1].copy(), out[:, :, 5].copy(), np.zeros_like(out[:, :, 1]),
                                               gain, decay, np.zeros(9), -weight))


ROWS_PER_MINUTE = 60 * 1000 // STEP_MS


def inflow_minutes(market, cal, pol, seed, world=NEUTRAL, stream_fn=None):
    """F7: each currency's client inflow per minute of the window (the desk's position change from client fills, USD
    m; a cross counts in both legs), on one calibration stream under `pol`."""
    st = (flow.stream if stream_fn is None else stream_fn)(seed, market, LAT, cal.pair_scale)
    res = simulate(market, cal, st, pol, world)
    f = res["status"] == 1
    minute = res["exec_row"][f] // ROWS_PER_MINUTE
    pair, change = st["pair"][f], st["side"][f] * st["z"][f]
    out = np.zeros((len(market.t_ms) // ROWS_PER_MINUTE + 1, 9))
    b, q = PAIR_BASE[pair], PAIR_QUOTE[pair]
    np.add.at(out, (minute[b >= 0], b[b >= 0]), -change[b >= 0])
    np.add.at(out, (minute[q >= 0], q[q >= 0]), change[q >= 0])
    return out[:-1]


def fit_toxicity(series, dt=60.0):
    """F7: maximum likelihood (Kalman filter) of the inflow model dZ = (m + theta) dt + sigma dW, dtheta = a theta dt +
    d dW', on per-minute increments of several days (a list of arrays (minutes,)), each day starting from the
    stationary law. Returns dict(m, a, d, sigma) per second."""
    from scipy.optimize import minimize
    from g10desk.unwind import kalman_nll

    allv = np.concatenate(series)
    starts = np.cumsum([0] + [len(y) for y in series[:-1]]).astype(np.int64)

    def nll(x):
        return kalman_nll(allv, starts, x[0], -np.exp(x[1]), np.exp(x[2]), np.exp(x[3]), dt)

    x0 = np.array([allv.mean() / dt, np.log(1 / 600.0), np.log(max(allv.std(), 1e-6) / dt / 10),
                   np.log(max(allv.std(), 1e-6) / np.sqrt(dt))])
    res = minimize(nll, x0, method="Nelder-Mead", options=dict(maxiter=2000, xatol=1e-6, fatol=1e-6))
    m, a, d, sig = res.x[0], -np.exp(res.x[1]), np.exp(res.x[2]), np.exp(res.x[3])
    return dict(m=float(m), a=float(a), d=float(d), sigma=float(sig), nll=float(res.fun))


UNWIND_HORIZON = 600.0           # F7's receding horizon, s


def unwind_policy(cal, gamma, mu, fits, alpha, name="toxicity filtered, optimal unwind (arXiv:2407.04510)"):
    """F7: C3's quotes, each currency hedged at arXiv:2407.04510's optimal rate q* = g^X q + g^theta thetahat + g^1
    from the stationary filter of its inflow toxicity (`fits`, per currency) and the receding-horizon gains of the
    paper's cost functional over UNWIND_HORIZON with terminal penalty alpha (eps = 2 eta, the desk's quadratic hedging
    cost; no transient impact in the neutral world; b = 0: the simulated clients do not react to the desk's trading)."""
    from g10desk import unwind
    n_h = 14 * 3600
    cs, cq, c0 = np.zeros((1, 9)), np.zeros((1, 9)), np.zeros((1, 9))
    gain, decay, drift = np.zeros(9), np.zeros(9), np.zeros(9)
    for i, fit in enumerate(fits):
        g = unwind.riccati(UNWIND_HORIZON, 6000, fit["a"], 0.0, 1.0, 0.0, 2 * float(cal.eta[i]), alpha, fit["m"])[0]
        _, k = unwind.stationary_filter(fit["a"], fit["d"], fit["sigma"])
        cq[0, i], cs[0, i], c0[0, i] = g[0], g[1], g[4]
        gain[i], decay[i], drift[i] = k, k - fit["a"], -fit["m"]
    mu = np.zeros((len(flow.TIERS), len(PAIRS))) if mu is None else mu
    a, b = riccati(cal, gamma, mu=mu)
    rep = lambda x: np.repeat(x, n_h + 1, axis=0)
    return Policy(name, a, b, True, 0, mu, br=(rep(cs), rep(cq), rep(c0), gain, decay, drift, np.ones(len(flow.TIERS))))


def readers(world, st, pol):
    """run2's reader arguments (u_flip, rd_rho, rd_sref, flat). Readers infer the desk's position from the inventory
    skew they are shown, scaled by the desk's own EUR slope 2 A_EUR at world.reader_q (fxmm's s_ref Q)."""
    rd_rho = np.zeros(_NT)
    rd_rho[world.reader_tier] = world.readers
    sref = max(2.0 * float(pol.a[0, 0]) * world.reader_q, 1e-12)
    u_flip = st["u_flip"] if "u_flip" in st else np.ones(st["row"].size)
    flat = np.zeros(_NT, np.bool_) if pol.flat is None else np.asarray(pol.flat, np.bool_)
    return u_flip, rd_rho, sref, flat


def flat_policy(base, tiers, name="flat ladder for readers (M9)"):
    """M9: the policy `base` with the tiers `tiers` shown a ladder without the inventory term (arXiv:2508.20225's
    "No Skew" for the price-reading tier)."""
    flat = np.zeros(_NT, np.bool_)
    flat[list(tiers)] = True
    return dataclasses.replace(base, name=name, flat=flat)


def signal_policy(cal, gamma=GAMMA, mu=None, name="client flow as a signal (M9b)"):
    """M9b: C3's rule (tier adverse selection) that also reads its own fills as a signal (the broker of
    arXiv:2401.05257 and 2506.08992 trades on its informed clients' flow). Each fill predicts its request's expected
    adverse move mu (bp, C3's walk-forward estimate) over the markout horizon; the decayed sum per currency gives an
    expected drift m (bp a second), which adds q'm to the stationary HJB and so moves the linear term to
    B - (A M)^-1 m, A and M unchanged (docs/method.md, M9b)."""
    a, b, m = theory.riccati(flow.classes(cal.pair_scale, cal.la_rate, mu), cal.sigma, cal.eta, gamma, return_m=True)
    return Policy(name, a, b, True, 0, mu, sig_k=np.linalg.inv(a @ m))


X_GRID = np.array([-0.6, -0.3, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0])


def memory_policy(cal, gamma=GAMMA, mu=None, name="memory-aware quoting (Hawkes state)"):
    """M8: the multi-currency rule with tier adverse selection whose A and B follow the expected flow. For each flow
    multiplier x on the grid the Hawkes tiers' rates are scaled by (1 + x) and the Riccati system solved; in the loop
    x = sum_t w_t (lambda_t / lambda_bar_t - 1), with w_t the tier's share of the flow curvature in M times the part of
    a burst that outlives the inventory's relaxation, beta_t / (beta_t + omega), omega the mean of diag(M A)."""
    tiers = flow.TIERS
    base = flow.classes(cal.pair_scale, cal.la_rate, mu)
    # flow.classes runs tier x pair x side x size, and the calibrated tiers have different numbers of sizes
    tier_of = np.repeat(np.arange(len(tiers)), [2 * len(PAIRS) * len(t["sizes"]) for t in tiers])
    assert tier_of.size == base["lam"].size
    hawkes = np.array(["rate" in t for t in tiers])
    a_grid, b_grid = [], []
    for x in X_GRID:
        c = dict(base)
        c["lam"] = base["lam"] * np.where(hawkes[tier_of], 1.0 + x, 1.0)
        a, b = theory.riccati(c, cal.sigma, cal.eta, gamma)
        a_grid.append(a)
        b_grid.append(b)
    a0, b0, m0 = theory.riccati(base, cal.sigma, cal.eta, gamma, return_m=True)
    omega = float(np.mean(np.diag(m0 @ a0)))
    _, _, h2 = theory.hamiltonian(base["mu"], base["alpha"], base["beta"])
    curv = 2 * h2 * base["lam"] * base["z"]
    share = np.array([curv[tier_of == t].sum() for t in range(len(tiers))])
    belief = flow.NOMINAL_TIERS                                    # what the desk assumes about the flow's memory
    decay = np.array([t["decay"] if "rate" in t else 0.0 for t in belief])
    branch = np.array([t["branching"] if "rate" in t else 0.0 for t in belief])
    mu0 = np.array([t["rate"] * (1 - t["branching"]) if "rate" in t else 0.0 for t in belief])
    weight = np.where(hawkes, share / share[hawkes].sum() * decay / (decay + omega), 0.0)
    mu = np.zeros((len(tiers), len(PAIRS))) if mu is None else mu
    i0 = int(np.argmin(np.abs(X_GRID)))
    return Policy(name, a_grid[i0], b_grid[i0], True, 0, mu,
                  memory=(True, decay, branch, mu0, weight, np.array(a_grid), np.array(b_grid), X_GRID))


def vr_policy(cal, gamma=GAMMA, mu=None, name="Volterra-Riccati quoting (arXiv:2608.02002)", level="mean"):
    """M8 in full: C3's rule (tier adverse selection) quoted and hedged with the Volterra-Riccati coefficients along
    the forecast of each tier's Hawkes intensity (g10desk/vr.py), recomputed from the desk's tracked memory at every
    row. At the mean flow it is C3's rule exactly. `level`: "mean", the pre-request forecast (eq. 32), solved by linear
    response (F8); "sf", state feedback (eq. 42): each request is quoted from the forecast that includes it; "sf_noise",
    state feedback with the covariance correction (eqs. 38, 44). "sf" and "sf_noise" carry the response to second
    order, the order of the covariance correction. Errors against the full Riccati flow: docs/method.md."""
    tiers = flow.TIERS
    base = flow.classes(cal.pair_scale, cal.la_rate, mu)
    tier_of = np.repeat(np.arange(len(tiers)), [2 * len(PAIRS) * len(t["sizes"]) for t in tiers])
    belief = flow.NOMINAL_TIERS                                    # what the desk assumes about the flow's memory
    hawkes = np.array(["rate" in t for t in belief])
    decay = np.array([t["decay"] if "rate" in t else 0.0 for t in belief])
    branch = np.array([t["branching"] if "rate" in t else 0.0 for t in belief])
    mu0 = np.array([t["rate"] * (1 - t["branching"]) if "rate" in t else 0.0 for t in belief])
    p = vr.pieces(base, tier_of, len(tiers), cal.eta, cal.sigma, gamma)
    kappa = decay * (1 - branch)
    w, v = vr.linear_response(p, kappa)
    w[~hawkes], v[~hawkes] = 0.0, 0.0                              # tiers without memory stay at their mean
    a_s, b_s = p["a_u"], p["b_u"]
    w2 = v2 = None
    if level != "mean":
        w2, v2 = vr.quadratic_response(p, kappa, w, v)
    if level == "sf_noise":
        rate = np.array([t["rate"] if "rate" in t else 0.0 for t in belief])
        jump = np.where(hawkes, branch * decay / np.where(hawkes, rate, 1.0), 0.0)   # a request's lift of the ratio
        na0, na1, nb0, nb1 = vr.noise_correction(p, kappa, w, v, jump, rate)
        a_s, b_s = a_s + na0.sum(0), b_s + nb0.sum(0)
        w, v = w + na1, v + nb1
    mu = np.zeros((len(tiers), len(PAIRS))) if mu is None else mu
    return Policy(name, a_s, b_s, True, 0, mu, memory=(True, decay, branch, mu0, np.ones(len(tiers)),
                                                       np.array([a_s, a_s]), np.array([b_s, b_s]),
                                                       np.array([0.0, 1.0])), vr_w=w, vr_v=v, vr_w2=w2, vr_v2=v2,
                  vr_mode=1 if level == "mean" else 2)


def impact_policies(cal, world, gamma=GAMMA, mu=None):
    """The multi-currency policy with tier adverse selection, blind to the desk's own transient impact and aware of it
    (the stationary policy of arXiv:2601.13421, carried to several currencies by theory.impact_terms)."""
    a, b, m = theory.riccati(flow.classes(cal.pair_scale, cal.la_rate, mu), cal.sigma, cal.eta, gamma, return_m=True)
    kappa = world.kappa0 * cal.hs / cal.hs[0]
    b0, keff = theory.impact_terms(a, m, kappa, world.rho_t, world.theta_p)
    mu = np.zeros((len(flow.TIERS), len(PAIRS))) if mu is None else mu
    return [Policy("impact-blind hedging", a, b, True, 0, mu),
            Policy("impact-aware hedging (arXiv:2601.13421)", a, b, True, 0, mu, b0=b0, keff=keff)]


def events(cal, st, pol):
    t, p = st["tier"], st["pair"]
    la = flow.TIERS[flow.LA]
    is_la = t == flow.LA
    alpha_d, beta_d = cal.alpha[t, p], cal.beta[t, p]
    esp = np.array([tier["channel"] == "ESP" for tier in flow.TIERS])[t]
    tol = pol.tol if pol.tol_by_tier is None else np.asarray(pol.tol_by_tier)[t]
    return dict(alpha_d=alpha_d, beta_d=beta_d,
                alpha_t=np.where(is_la, la["sharpness"] * la["cost"], alpha_d),
                beta_t=np.where(is_la, la["sharpness"] / cal.pair_scale[p], beta_d),
                mu=pol.mu[t, p], ll=esp & pol.last_look, tol=tol * cal.pair_scale[p])


def _schedule_args(pol, start):
    """run2's (ab_rows, ab_a, ab_b): the coefficients through the day (F1), or none."""
    if pol.ab is None:
        return 0, np.zeros((1, 9, 9)), np.zeros((1, 9))
    if start != 0:
        raise ValueError("a coefficient schedule starts at the window's first row")
    if pol.memory is not None:
        raise ValueError("a coefficient schedule cannot run with the Hawkes memory, which sets A and B at every row")
    return pol.ab[2], pol.ab[0], pol.ab[1]


def _table_args(pol):
    """run2's per-currency value and speed tables (F6), or none."""
    if pol.nv is None:
        return False, np.zeros((9, 2, 1)), np.zeros((9, 2, 1)), 0.0, 1.0, np.zeros(9), np.ones(9), np.ones(9, np.int64)
    v, u, q0, dq, x0, dx, nx = pol.nv
    if v.shape[1] < 2 or u.shape[1] < 2:
        raise ValueError("value and speed tables need at least two inventory nodes")
    return True, v, u, float(q0), float(dq), x0, dx, np.asarray(nx, np.int64)


def _lastlook_args(pol, st):
    """run2's (ll_opt, ll_w, ll_m, ll_nu): each tier's reputation value and each request's latency mark (F5), or none."""
    n = st["row"].size
    if pol.ll is None:
        return False, np.zeros((_NT, 2)), np.zeros(n), np.ones(n)
    w, m_tp, nu_tp = pol.ll
    return True, w, m_tp[st["tier"], st["pair"]], nu_tp[st["tier"], st["pair"]]


def _broker_args(pol):
    """run2's filtered-flow hedging arguments (F9, F7): (br_on, br_cs, br_cq, br_c0, br_gain, br_decay, br_drift, br_w),
    or none."""
    if pol.br is None:
        return (False, np.zeros((1, 9)), np.zeros((1, 9)), np.zeros((1, 9)), np.zeros(9), np.zeros(9), np.zeros(9),
                np.zeros(_NT))
    return (True,) + tuple(pol.br)


def _rl_args(pol, st, cal):
    """run2's reinforcement-learning arguments (F11) and the log arrays it fills: (args, logs)."""
    from g10desk import hsn
    n = st["row"].size
    if getattr(pol, "rl", None) is None:
        args = (False, np.zeros(hsn.n_params()), np.zeros((1, 2)), np.zeros((9, 9)), np.zeros(1), False,
                np.zeros((1, hsn.C, hsn.L)), np.zeros((1, hsn.N_SCALAR)), np.zeros((1, 2)), np.zeros((1, 2)),
                np.zeros(1, np.bool_), np.zeros(2))
        return args, None
    if 2 * len(flow.TIERS) != hsn.C or 6 + len(flow.TIERS) != hsn.N_SCALAR:
        raise ValueError("the network's channels and scalar state are laid out for six tiers")
    rl = pol.rl
    eps = (np.zeros((n, 2)) if rl["greedy"] else np.random.default_rng(rl["seed"]).standard_normal((n, 2)))
    m = n if rl["log"] else 1
    logs = dict(rl_gaps=np.full((m, hsn.C, hsn.L), np.inf), rl_sc=np.zeros((m, hsn.N_SCALAR)),
                rl_act=np.zeros((m, 2)), rl_cum=np.zeros((m, 2)), rl_dec=np.zeros(m, np.bool_), rl_end=np.zeros(2))
    args = (True, np.asarray(rl["par"], float), eps, cal.sigma, cal.pair_scale[st["pair"]], bool(rl["log"]),
            logs["rl_gaps"], logs["rl_sc"], logs["rl_act"], logs["rl_cum"], logs["rl_dec"], logs["rl_end"])
    return args, logs


def _ref_args(pol, st):
    """run2's (ref_on, ref_shift): each request quoted around the micro-price (the stream's "micro_bp"), or not."""
    if not pol.micro:
        return False, np.zeros(1)
    return True, np.asarray(st["micro_bp"], float)


def _lq_args(pol):
    """run2's (lq_on, lq_qx, lq_h, lq_cq, lq_cx, lq_c0): the multi-currency impact-aware rule's coefficients, or none."""
    if pol.lq is None:
        zero = np.zeros((9, 9))
        return False, zero, zero, zero, zero, np.zeros(9)
    return (True, *pol.lq)


def _ro_args(pol, start, stop):
    """run2's (ro_on, ro_keep, ro_var, ro_vcap, ro_dd, ro_dmult, ro_ev, ro_cap, ro_ba): the risk layer, its event
    multipliers cut to the rows simulated, or none."""
    if pol.ro is None:
        return False, 1.0, np.ones(9), 1.0, 0.0, 1.0, np.ones(1), np.zeros(9), np.zeros(9)
    keep, var_row, vcap, dd, dmult, ev, cap, b_a = pol.ro
    return True, keep, var_row, vcap, dd, dmult, np.ascontiguousarray(ev[start:stop]), cap, b_a


def impact_lq_policy(cal, world, gamma=GAMMA, mu=None, name="impact-aware, multi-currency quadratic value"):
    """The multi-currency impact-aware rule (g10desk/impact_lq.py; not registered): the stationary quadratic value of the
    positions and the world's transient displacements, hedging every HEDGE_EVERY rows at the net quadratic cost eta -
    kappa dt_h / 2 a second (the book walk less the new chunk's own mark), quoting at its shadow prices with C3's tier
    adverse selection mu."""
    from g10desk import impact_lq
    dt_h = HEDGE_EVERY * STEP_MS / 1000
    kappa = world.kappa0 * cal.hs / cal.hs[0]
    classes = flow.classes(cal.pair_scale, cal.la_rate, mu)
    s = impact_lq.riccati(classes, cal.sigma, cal.eta - kappa / 2 * dt_h, gamma, kappa, world.rho_t, world.theta_p)
    ctl = impact_lq.controls(s["p"], s["b"], kappa, cal.eta, dt_h, world.theta_p)
    mu = np.zeros((len(flow.TIERS), len(PAIRS))) if mu is None else mu
    return Policy(name, ctl["a"], ctl["b"], True, 0, mu, lq=(ctl["qx"], ctl["h"], ctl["cq"], ctl["cx"], ctl["c0"]))


def simulate(market, cal, st, pol, world=NEUTRAL, start=0, stop=None, sched=None):
    ev = events(cal, st, pol)
    rl_args, rl_logs = _rl_args(pol, st, cal)
    kappa = world.kappa0 * cal.hs / cal.hs[0]
    res = run2(market.value[start:stop], market.half_spread_bp[start:stop], st["row"] - start, st["pair"], st["side"],
               st["z"], st["u"], st["u_rep"], st["tier"], ev["alpha_d"], ev["beta_d"], ev["alpha_t"], ev["beta_t"],
               ev["mu"], ev["ll"], ev["tol"], PAIR_BASE, PAIR_QUOTE, pol.a, pol.b, cal.eta, pol.skew, pol.mode, LIMIT,
               HEDGE_EVERY, LAT, HOLD, STEP_MS / 1000, SNAP_EVERY, kappa, world.rho_t, world.theta_p, pol.ll_mode,
               world.rep_rho, world.rep_g, len(flow.TIERS), np.zeros((1, 9)) if sched is None else sched,
               np.zeros(9) if pol.b0 is None else pol.b0, np.zeros(9) if pol.keff is None else pol.keff,
               st["client"] if "client" in st else np.zeros(st["row"].size, np.int64),
               np.zeros(1) if pol.k_prior is None else pol.k_prior, pol.w0, cal.pair_vol,
               int(AS_HORIZON * 1000 / STEP_MS), float(np.sqrt(AS_HORIZON)), pol.learn, pol.ext_gate,
               *(_NO_MEMORY if pol.memory is None else pol.memory), *world_gate(world),
               np.zeros(_NT) if pol.hr_kappa is None else pol.hr_kappa,
               np.zeros(_NT) if pol.hr_target is None else pol.hr_target,
               pol.sig_k is not None, float(AS_HORIZON), np.zeros((9, 9)) if pol.sig_k is None else pol.sig_k,
               *readers(world, st, pol), 0 if pol.vr_w is None else pol.vr_mode,
               np.zeros((_NT, 9, 9)) if pol.vr_w is None else pol.vr_w,
               np.zeros((_NT, 9)) if pol.vr_v is None else pol.vr_v,
               np.zeros((_NT, _NT, 9, 9)) if pol.vr_w2 is None else pol.vr_w2,
               np.zeros((_NT, _NT, 9)) if pol.vr_v2 is None else pol.vr_v2,
               *_schedule_args(pol, start), *_table_args(pol), *_lastlook_args(pol, st), *_broker_args(pol),
               *rl_args, *_ref_args(pol, st), *_lq_args(pol), *_ro_args(pol, start, stop))
    keys = ("status", "delta", "exec_row", "pnl", "snap_q", "snap_pnl", "spread", "inventory", "hedge_spread",
            "hedge_impact", "hedge_volume", "q_end", "disp_end", "book_cost")
    out = dict(zip(keys, res))
    out["exec_row"] = np.where(out["exec_row"] >= 0, out["exec_row"] + start, -1)
    if rl_logs is not None:
        out.update(rl_logs)                # filled in place by run2
    return out


def mid_at(market, rows, pairs):
    rows = np.clip(rows, 0, len(market.t_ms) - 1)
    b, q = PAIR_BASE[pairs], PAIR_QUOTE[pairs]
    vb = np.where(b >= 0, market.value[rows, np.maximum(b, 0)], 1.0)
    vq = np.where(q >= 0, market.value[rows, np.maximum(q, 0)], 1.0)
    return vb / vq


def markouts(market, st, res, horizons):
    """Desk P&L per unit of each fill (bp), spread included, at each horizon (s) after the fill."""
    f = res["status"] == 1
    x, p, s = res["exec_row"][f], st["pair"][f], st["side"][f]
    m0 = mid_at(market, x, p)
    spread_bp = res["pnl"][f] / st["z"][f]
    return f, np.stack([spread_bp - s * (mid_at(market, x + int(h * 1000 / STEP_MS), p) / m0 - 1) * 1e4
                        for h in horizons], axis=1)


def adverse_selection_sums(market, cal, pol, seed, world=None, stream_fn=None):
    """Per-tier (sum of z x normalised adverse move, sum of z) on one calibration stream of this market window."""
    h = int(AS_HORIZON * 1000 / STEP_MS)
    st = (flow.stream if stream_fn is None else stream_fn)(seed, market, LAT, cal.pair_scale, 0, len(market.t_ms) - h)
    res = simulate(market, cal, st, pol, NEUTRAL if world is None else world)
    f = res["status"] == 1
    x, p, s, z = res["exec_row"][f], st["pair"][f], st["side"][f], st["z"][f]
    move = s * (mid_at(market, x + h, p) / mid_at(market, x, p) - 1) * 1e4 / (cal.pair_vol[p] * np.sqrt(AS_HORIZON))
    num = np.bincount(st["tier"][f], weights=move * z, minlength=len(flow.TIERS))
    den = np.bincount(st["tier"][f], weights=z, minlength=len(flow.TIERS))
    return num, den


def mu_from_sums(cal, num, den):
    k = num / np.maximum(den, 1e-12)
    return np.clip(k, 0, None)[:, None] * cal.pair_vol[None, :] * np.sqrt(AS_HORIZON), k


def summarise(cal, st, res):
    f = res["status"] == 1
    legs = (PAIR_BASE[st["pair"]] >= 0).astype(int) + (PAIR_QUOTE[st["pair"]] >= 0)
    risk_volume = np.sum(st["z"][f] * legs[f])
    q = res["snap_q"]
    risk_1h = np.sqrt(np.maximum(np.einsum("ti,ij,tj->t", q, cal.sigma, q), 0) * 3600)
    total = res["spread"] + res["inventory"] - res["hedge_spread"] - res["hedge_impact"]
    tiers = len(flow.TIERS)
    rej = res["status"] == 2
    # M4: hourly 99% VaR of the inventory P&L, forecast from the position at the start of each hour and the calibration
    # covariance, against the inventory P&L realised over the hour
    per_hour = 3600 * 1000 // (STEP_MS * SNAP_EVERY)
    starts = np.arange(0, len(q) - per_hour, per_hour)
    var99 = 2.326 * np.sqrt(np.maximum(np.einsum("ti,ij,tj->t", q[starts], cal.sigma, q[starts]), 0) * 3600)
    inv_path = res["snap_pnl"][:, 1]
    realised = inv_path[starts + per_hour] - inv_path[starts]
    exceed = int(np.sum((realised < -var99) & (var99 > 0)))
    n_var = int(np.sum(var99 > 0))
    path = np.concatenate([[0.0], res["snap_pnl"].sum(axis=1)])           # the day's P&L at each snapshot
    max_drawdown = float(np.max(np.maximum.accumulate(path) - path))
    # the rule's own risk charge: the integral of q' Sigma q dt over the day, from the snapshots (bp^2 x USD m^2)
    risk_int = float(np.einsum("ti,ij,tj->", q, cal.sigma, q) * SNAP_EVERY * STEP_MS / 1000)
    return dict(total=total, var_exceed=exceed, var_hours=n_var, max_drawdown=max_drawdown, risk_int=risk_int,
                spread=res["spread"], inventory=res["inventory"],
                hedge_spread=-res["hedge_spread"],
                hedge_impact=-res["hedge_impact"], client_volume=float(np.sum(st["z"][f])),
                hedge_volume=res["hedge_volume"], internalisation=1 - res["hedge_volume"] / max(risk_volume, 1e-12),
                risk_1h=float(np.mean(risk_1h)), fills=np.bincount(st["tier"][f], minlength=tiers),
                requests=np.bincount(st["tier"][res["status"] != 3], minlength=tiers),
                rejects=np.bincount(st["tier"][rej], minlength=tiers),
                reject_pnl=np.bincount(st["tier"][rej], weights=res["pnl"][rej], minlength=tiers),
                spread_by_tier=np.bincount(st["tier"][f], weights=res["pnl"][f], minlength=tiers),
                volume_by_tier=np.bincount(st["tier"][f], weights=st["z"][f], minlength=tiers))
