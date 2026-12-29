"""Simulated client flow: six tiers, Hawkes arrivals, size ladders, information and latency arbitrage.

Every parameter here is illustrative, chosen to be plausible for a mid-sized G10 spot desk, and not calibrated:
calibration to published figures (BIS 2025 turnover shares, hit ratios, internalisation horizons) is M2. One stream is
drawn per seed and shared by every policy (common random numbers): arrival times, tiers, pairs, sizes, sides, the
informed flags and the uniforms that decide whether a quote is hit are all fixed before any policy runs.

A tier's hit curve is logistic in the markup (bp from the client's view of mid), specified by the optimal markup at zero
inventory in EURUSD and the hit ratio there; markups in other pairs scale with the pair's spread. Informed clients trade
in the direction of the pair's real move over their horizon. Latency arbitrageurs fire when the market has moved by more
than their threshold within the desk's price latency, and take the stale side.
"""
import numpy as np

from g10desk import theory
from g10desk.market import PAIR_BASE, PAIR_QUOTE
from g10desk.universe import PAIRS

PAIR_WEIGHT_PROTOTYPE = dict(zip(PAIRS, (0.28, 0.17, 0.10, 0.07, 0.06, 0.05, 0.03, 0.02, 0.02,     # USD pairs
                                         0.04, 0.04, 0.03, 0.02, 0.02, 0.03, 0.02)))               # crosses

TIERS_PROTOTYPE = (
    # name, channel, requests a second (all pairs), Hawkes branching ratio and decay (1/s), sizes (USD m) and weights,
    # markup (bp, EURUSD) and hit ratio at zero inventory, informed share and horizon (s), share of requests buying USD
    dict(name="real money", channel="RFQ", rate=0.010, branching=0.3, decay=1 / 120, sizes=(10, 25, 50, 100),
         size_p=(0.4, 0.3, 0.2, 0.1), markup=0.3, hit=0.25, informed=0.1, horizon=300, buy_usd=0.5),
    dict(name="corporates", channel="RFQ", rate=0.020, branching=0.2, decay=1 / 300, sizes=(1, 2, 5, 10),
         size_p=(0.3, 0.3, 0.3, 0.1), markup=1.5, hit=0.5, informed=0.0, horizon=300, buy_usd=0.6),
    dict(name="hedge funds", channel="ESP", rate=0.030, branching=0.5, decay=1 / 30, sizes=(5, 10, 25),
         size_p=(0.4, 0.4, 0.2), markup=0.2, hit=0.3, informed=0.5, horizon=60, buy_usd=0.5),
    dict(name="regional banks", channel="ESP", rate=0.020, branching=0.3, decay=1 / 60, sizes=(2, 5, 10),
         size_p=(0.4, 0.4, 0.2), markup=0.4, hit=0.4, informed=0.1, horizon=300, buy_usd=0.5),
    dict(name="retail aggregators", channel="ESP", rate=0.100, branching=0.5, decay=1 / 20, sizes=(0.5, 1, 2),
         size_p=(0.5, 0.3, 0.2), markup=0.5, hit=0.5, informed=0.0, horizon=60, buy_usd=0.5),
    dict(name="latency arbitrage", channel="ESP", fire=0.8, threshold=0.3, sizes=(1, 2, 5), size_p=(0.5, 0.3, 0.2),
         sharpness=30.0, cost=0.05),
)

# M2 calibration (docs/calibration.md). Pair weights: BIS Triennial
# Survey 2025, final data, global spot turnover by pair, USD m a day (GBPJPY has no global final figure: set equal to
# AUDJPY's, an assumption).
BIS_SPOT = {"EURUSD": 577362.000124, "USDJPY": 476758.776996, "GBPUSD": 189662.175887, "AUDUSD": 154516.778112,
            "USDCAD": 140334.413785, "USDCHF": 123365.490923, "NZDUSD": 43142.776639, "USDNOK": 22459.290369,
            "USDSEK": 24925.112811, "EURJPY": 38397.466235, "EURGBP": 45421.503095, "EURCHF": 34321.904674,
            "EURNOK": 14957.948213, "EURSEK": 17158.019430, "GBPJPY": 18916.231466, "AUDJPY": 18916.231466}
PAIR_WEIGHT = {p: BIS_SPOT[p] / sum(BIS_SPOT.values()) for p in PAIRS}
# Tier notional: BIS 2025 final global spot turnover by counterparty, USD m a day: institutional investors plus the
# official sector (real money), non-financial customers (corporates), hedge funds and proprietary trading firms,
# non-reporting banks (regional banks), other financial institutions (retail aggregators).
BIS_CUSTOMER = {"real money": 441415.020502 + 26596.455513, "corporates": 144365.943567,
                "hedge funds": 356764.266349, "regional banks": 703436.529844, "retail aggregators": 91045.201023}
DESK_SHARE = 0.01            # the desk's share of customer spot turnover: an assumption (a mid-sized dealer)
# Hit curves: arXiv:2112.02269's fitted EURUSD tiers (p. 4), (alpha, beta) = (-0.3, 5/bp), less price-sensitive, and
# (-1.9, 15/bp), price-sensitive; stored as (optimal markup at zero inventory, hit ratio there).
FITTED = {"less": (-0.3, 5.0), "more": (-1.9, 15.0)}
CURVE_OF = {"real money": "less", "regional banks": "less", "hedge funds": "more", "retail aggregators": "more"}


def _curve(alpha, beta):
    m = float(theory.optimal_markup(0.0, alpha, beta))
    return m, float(theory.hit_prob(m, alpha, beta))


def _calibrated():
    """TIERS_PROTOTYPE with published hit curves, the BIS tier mix and pair weights, and the request rate of each tier
    set so that its expected notional (rate x mean size x hit ratio) is DESK_SHARE of its BIS customer turnover."""
    tiers = []
    for t in TIERS_PROTOTYPE:
        t = dict(t)
        if t["name"] in CURVE_OF:
            t["markup"], t["hit"] = _curve(*FITTED[CURVE_OF[t["name"]]])
        if t["name"] == "regional banks":
            t["informed"] = 0.2      # banks' flow carries information (Ranaldo and Somogyi); the size is an assumption
        if t["name"] in BIS_CUSTOMER:
            notional = DESK_SHARE * BIS_CUSTOMER[t["name"]] / 86_400              # USD m a second
            t["rate"] = notional / (float(np.dot(t["sizes"], t["size_p"])) * t["hit"])
        tiers.append(t)
    return tuple(tiers)


TIERS = _calibrated()
LA = len(TIERS) - 1
NOMINAL_TIERS = TIERS        # the desk's beliefs about the flow, kept when a robustness run changes TIERS
DESK_VIEW_OF_LA = 2          # the desk prices latency arbitrageurs on the hedge-fund curve until it learns otherwise


def hawkes_times(rng, rate, branching, decay, horizon):
    """Arrival times on [0, horizon) of a Hawkes process with exponential kernel and mean rate `rate`, simulated
    through its cluster representation (immigrants, then generations of children)."""
    gen = rng.uniform(0, horizon, rng.poisson(rate * (1 - branching) * horizon))
    out = [gen]
    while gen.size:
        k = rng.poisson(branching, gen.size)
        gen = np.repeat(gen, k) + rng.exponential(1 / decay, k.sum())
        gen = gen[gen < horizon]
        out.append(gen)
    return np.sort(np.concatenate(out))


def tier_curves(pair_scale):
    """Per tier and pair: (alpha, beta) of the hit curve in bp, markups scaled by the pair's spread."""
    alpha, beta = np.empty((len(TIERS), len(PAIRS))), np.empty((len(TIERS), len(PAIRS)))
    for t, tier in enumerate(TIERS):
        src = TIERS[DESK_VIEW_OF_LA] if t == LA else tier
        a, b = theory.logistic_from_quote(src["markup"] * pair_scale, src["hit"])
        alpha[t], beta[t] = a, b
    return alpha, beta


def stream(seed, market, lat_steps, pair_scale, start=0, stop=None):
    """One seed's requests on the grid rows [start, stop) of `market`, sorted by grid row.

    Returns a dict of arrays: row, tier, pair, side (+1 the client buys the pair's base currency), z (USD m), u (the
    uniform that decides a hit), informed (bool).
    """
    stop = len(market.t_ms) if stop is None else stop
    step = market.step_ms / 1000
    horizon = (stop - start) * step
    mids = market.pair_mid(slice(start, stop))
    cols = {k: [] for k in ("row", "tier", "pair", "side", "z", "u", "informed")}
    for t, tier in enumerate(TIERS):
        rng = np.random.default_rng([seed, t])
        if t == LA:
            lag = mids[lat_steps:] / mids[:-lat_steps] - 1
            move = lag * 1e4 / pair_scale                       # in EURUSD-spread units
            fired = np.abs(move) > tier["threshold"]
            onset = fired & ~np.vstack([np.zeros((1, fired.shape[1]), bool), fired[:-1]])
            rows, pairs = np.nonzero(onset)
            keep = rng.uniform(size=rows.size) < tier["fire"]
            rows, pairs = rows[keep] + lat_steps, pairs[keep]
            side = np.sign(move[rows - lat_steps, pairs]).astype(int)
            informed = np.ones(rows.size, bool)
        else:
            times = hawkes_times(rng, tier["rate"], tier["branching"], tier["decay"], horizon)
            rows = (times / step).astype(int)
            w = np.array([PAIR_WEIGHT[p] for p in PAIRS])
            pairs = rng.choice(len(PAIRS), rows.size, p=w / w.sum())
            # uninformed side: buy USD with probability buy_usd (for a cross, buy the base with probability 1/2)
            usd_base = PAIR_BASE[pairs] < 0
            usd_quote = PAIR_QUOTE[pairs] < 0
            p_buy_base = np.where(usd_base, tier["buy_usd"], np.where(usd_quote, 1 - tier["buy_usd"], 0.5))
            side = np.where(rng.uniform(size=rows.size) < p_buy_base, 1, -1)
            informed = rng.uniform(size=rows.size) < tier["informed"]
            h = int(tier["horizon"] / step)
            fut = mids[np.minimum(rows + h, len(mids) - 1), pairs] / mids[rows, pairs] - 1
            side = np.where(informed & (fut != 0), np.sign(fut), side).astype(int)
        z = rng.choice(tier["sizes"], rows.size, p=tier["size_p"]).astype(float)
        cols["row"].append(rows + start)
        cols["tier"].append(np.full(rows.size, t))
        cols["pair"].append(pairs)
        cols["side"].append(side)
        cols["z"].append(z)
        cols["u"].append(rng.uniform(size=rows.size))
        cols["informed"].append(informed)
        # the reputation and reader uniforms come from their own generators, so the draws above are unchanged by them
        cols.setdefault("u_rep", []).append(np.random.default_rng([seed, t, 99]).uniform(size=rows.size))
        cols.setdefault("u_flip", []).append(np.random.default_rng([seed, t, 98]).uniform(size=rows.size))
    out = {k: np.concatenate(v) for k, v in cols.items()}
    order = np.lexsort((out["tier"], out["row"]))
    return {k: v[order] for k, v in out.items()}


CLIENTS = (10, 20, 8, 10, 5, 3)          # named clients per tier (the C7 world)
TOXICITY_SHAPE = 0.5                     # client informed share = tier share x Gamma(0.5, 2): mean 1, a few far above it


def client_universe(universe_seed=424242):
    """Per client: tier and informed share (fixed across days and seeds: the clients are the desk's franchise)."""
    tiers, shares = [], []
    for t, tier in enumerate(TIERS):
        rng = np.random.default_rng([universe_seed, t])
        g = rng.gamma(TOXICITY_SHAPE, 1 / TOXICITY_SHAPE, CLIENTS[t])
        base = tier.get("informed", 1.0)
        tiers.extend([t] * CLIENTS[t])
        shares.extend(np.minimum(base * g, 1.0))
    return np.array(tiers), np.array(shares)


def stream_clients(seed, market, lat_steps, pair_scale, start=0, stop=None):
    """flow.stream with each request assigned to a named client of its tier and, for the Hawkes tiers, informed with
    that client's share instead of the tier's; latency arbitrageurs stay as in flow.stream. Separate draws, so
    flow.stream's output is unchanged."""
    st = stream(seed, market, lat_steps, pair_scale, start, stop)
    c_tier, c_share = client_universe()
    first = np.concatenate([[0], np.cumsum(CLIENTS)[:-1]])
    stop = len(market.t_ms) if stop is None else stop
    mids = market.pair_mid(slice(start, stop))
    step = market.step_ms / 1000
    client = np.empty(st["row"].size, np.int64)
    informed = st["informed"].copy()
    side = st["side"].copy()
    for t, tier in enumerate(TIERS):
        sel = np.nonzero(st["tier"] == t)[0]
        rng = np.random.default_rng([seed, t, 7])
        client[sel] = first[t] + rng.integers(0, CLIENTS[t], sel.size)
        if t == LA:
            continue
        inf = rng.uniform(size=sel.size) < c_share[client[sel]]
        rows = st["row"][sel] - start
        h = int(tier["horizon"] / step)
        fut = mids[np.minimum(rows + h, len(mids) - 1), st["pair"][sel]] / mids[rows, st["pair"][sel]] - 1
        uninformed_side = np.where(rng.uniform(size=sel.size) < 0.5, 1, -1)
        side[sel] = np.where(inf & (fut != 0), np.sign(fut), np.where(st["informed"][sel], uninformed_side,
                                                                        st["side"][sel])).astype(int)
        informed[sel] = inf
    st.update(client=client, informed=informed, side=side)
    return st


def classes(pair_scale, la_rate, mu=None):
    """The theory's request classes (tier x pair x side x size) with their mean arrival rates, for the Riccati system.

    la_rate: latency-arbitrage requests a second per pair (measured on the calibration window).
    mu: (tiers, pairs) expected adverse move (bp) the desk assigns to a fill, or None for zero.
    """
    alpha, beta = tier_curves(pair_scale)
    rows = []
    w = np.array([PAIR_WEIGHT[p] for p in PAIRS])
    w = w / w.sum()
    for t, tier in enumerate(TIERS):
        for j, pair in enumerate(PAIRS):
            for side in (1, -1):
                for z, pz in zip(tier["sizes"], tier["size_p"]):
                    if t == LA:
                        lam = la_rate[j] * 0.5 * pz
                    else:
                        b, q = PAIR_BASE[j], PAIR_QUOTE[j]
                        p_buy = tier["buy_usd"] if b < 0 else 1 - tier["buy_usd"] if q < 0 else 0.5
                        lam = tier["rate"] * w[j] * (p_buy if side == 1 else 1 - p_buy) * pz
                    v = np.zeros(9)
                    if PAIR_BASE[j] >= 0:
                        v[PAIR_BASE[j]] -= side * z
                    if PAIR_QUOTE[j] >= 0:
                        v[PAIR_QUOTE[j]] += side * z
                    rows.append((lam, z, v, alpha[t, j], beta[t, j], 0.0 if mu is None else mu[t, j]))
    lam, z, v, a, b, mu = zip(*rows)
    return {"lam": np.array(lam), "z": np.array(z), "v": np.array(v), "alpha": np.array(a), "beta": np.array(b),
            "mu": np.array(mu)}
