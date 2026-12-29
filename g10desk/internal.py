"""Market making with an internal exchange (M10): the model of Barzykin, Boyce and Neuman, "FX Market Making with
Internal Liquidity" (arXiv:2512.04603), rebuilt from the paper's equations alone (the
authors' code has no licence and is not used).

Units as in the paper's Section 3: sizes in USD m, depths and the client's offset rho in bp, money in bp x USD m
(USD 100), time in seconds.

The dealer quotes depths delta^{i,z} (i = b, a; z in Z = {1, 5, 10}) to OTC clients, who trade at rate
lam^z exp(-kappa^z delta), and may take, one unit at a time at S + rho, a client's resting sell order of remaining size
l on the internal exchange. The client cancels at rate nu (l -> l - lbar), places a new order at rate mu when none
rests (l -> l + lbar), and when a take empties the order it is replenished to lbar with probability p. With
v = x + q s + h(t, q, l) the HJB-QVI (2.7) is
    0 = max{ h_t - phi q^2 - psi l^+ + sum_{z, i} z lam^z / (e kappa^z) exp(kappa^z (h(q +- z, l) - h(q, l)) / z)
               + nu (h(q, l - lbar) - h) 1{l > 0} + mu (h(q, l + lbar) - h) 1{l <= 0},
             (M h)(q, l) - h(q, l) },
    (M h)(q, l) = p h(q + 1, lbar) + (1 - p) h(q + 1, 0) - rho  if l = 1,   h(q + 1, l - 1) - rho  if l > 1,
h(T) = -alpha q^2, optimal depths (2.8) delta^{i,z} = 1 / kappa^z + (h(q, l) - h(q +- z, l)) / z (+ for the bid),
and the dealer takes where the second term attains the maximum (the execution region).

Solver (this repository's; the paper states only "a backward Euler scheme"): explicit Euler backward in time for the
continuation term, then the obstacle h >= M h imposed exactly by one sweep in decreasing q. A take moves q to q + 1, so
once h(q + 1, .) is final h(q, .) is too, and chains of instantaneous takes (the iceberg's replenished units) are
resolved without iteration. Inventory lives on [-q_max, q_max]; a trade that would leave it is not quoted and a take
at q_max is not allowed. The order size l lives on [1 - lbar, lbar] (a cancellation subtracts lbar).

Monte Carlo (Section 4): steps of length `step`; in each, the dealer first takes (the optimal strategy while in the
execution region, Algorithm 1's naive benchmark one unit if q < 0), then quotes from the resulting state, each of the
six OTC streams trades at most once with probability 1 - exp(-rate step), then the client may cancel or place an
order. The paper does not state its event scheme. P&L is kept as its edge (sum of z delta over OTC fills minus rho per
take) and the integral of q^2 dt: with S a martingale independent of the fills, E[P&L] equals the mean edge and
Var[P&L] = Var[edge] + sigma^2 E[int q^2 dt], sigma (bp per root second) not being stated in the paper.
"""
import dataclasses

import numpy as np
from numba import njit

Z = np.array([1, 5, 10])
KAPPA = np.array([1.5, 1.0, 0.5])               # bp^-1
LAM = np.array([0.2, 0.005, 0.001])             # s^-1, each side
PHI = ALPHA = 0.001
PSI = 0.01
T = 300.0
STEP = 0.3                                      # Monte Carlo step (Section 4)
IOTA = 0.1                                      # naive benchmark's margin (Section 4)
# (lbar, p, mu, nu) of the client algorithms (Section 3, p. 6); NO_ORDER never rests, so its l = 0 state is the
# model without an internal exchange (the Avellaneda-Stoikov ladder of Algorithm 1)
ALGOS = {"iceberg": (1, 0.9, 0.0, 0.001), "twap": (1, 0.0, 0.05, 0.001), "full amount": (10, 0.0, 0.0, 0.001)}
NO_ORDER = (1, 0.0, 0.0, 0.0)


@njit(cache=True)
def _solve(q_max, lbar, p, mu, nu, rho, phi, alpha, psi, horizon, dt, z, kappa, lam):
    nq, nl = 2 * q_max + 1, 2 * lbar
    h = np.empty((nq, nl))
    for i in range(nq):
        h[i, :] = -alpha * (i - q_max) ** 2
    new = np.empty_like(h)
    take = np.zeros((nq, nl), dtype=np.bool_)
    e1 = np.exp(-1.0)
    for _ in range(int(round(horizon / dt))):
        for i in range(nq):
            q = i - q_max
            for j in range(nl):
                l = j + 1 - lbar
                hc = h[i, j]
                r = -phi * q * q - psi * max(l, 0)
                for k in range(z.size):
                    c = z[k] * lam[k] * e1 / kappa[k]
                    if i + z[k] < nq:
                        r += c * np.exp(kappa[k] * (h[i + z[k], j] - hc) / z[k])
                    if i - z[k] >= 0:
                        r += c * np.exp(kappa[k] * (h[i - z[k], j] - hc) / z[k])
                if l > 0:
                    r += nu * (h[i, j - lbar] - hc)
                else:
                    r += mu * (h[i, j + lbar] - hc)
                new[i, j] = hc + dt * r
        take[:, :] = False
        for i in range(nq - 2, -1, -1):
            for j in range(lbar, nl):                       # l >= 1
                if j == lbar:                               # the last unit: replenished with probability p
                    m = p * new[i + 1, nl - 1] + (1 - p) * new[i + 1, lbar - 1] - rho
                else:
                    m = new[i + 1, j - 1] - rho
                if m > new[i, j]:
                    new[i, j] = m
                    take[i, j] = True
        h, new = new, h
    return h, take


@dataclasses.dataclass
class Solution:
    h: np.ndarray           # h(0, q, l): rows q = -q_max..q_max, columns l = 1 - lbar..lbar
    take: np.ndarray        # the execution region at t = 0, same shape
    q_max: int
    lbar: int

    def col(self, l):
        return l + self.lbar - 1

    def q_star(self, l=None):
        """The largest inventory at which the dealer takes the order of size l (default lbar) at t = 0; None if never."""
        qs = np.nonzero(self.take[:, self.col(self.lbar if l is None else l)])[0]
        return int(qs.max()) - self.q_max if qs.size else None

    def depths(self):
        """Optimal depths (2.8) at t = 0, bid and ask arrays (q, l, size); inf where the trade would leave the grid."""
        n = self.h.shape[0]
        bid = np.full(self.h.shape + (Z.size,), np.inf)
        ask = np.full(self.h.shape + (Z.size,), np.inf)
        for k, z in enumerate(Z):
            bid[:n - z, :, k] = 1 / KAPPA[k] + (self.h[:n - z] - self.h[z:]) / z
            ask[z:, :, k] = 1 / KAPPA[k] + (self.h[z:] - self.h[:n - z]) / z
        return bid, ask


def solve(algo, rho, q_max=30, dt=0.01, horizon=T, phi=PHI, alpha=ALPHA, psi=PSI):
    """Solve (2.7) for a client algorithm (a name in ALGOS or a tuple (lbar, p, mu, nu)) and offset rho (bp)."""
    lbar, p, mu, nu = ALGOS[algo] if isinstance(algo, str) else algo
    h, take = _solve(q_max, lbar, p, mu, nu, rho, phi, alpha, psi, horizon, dt, Z, KAPPA, LAM)
    return Solution(h, take, q_max, lbar)


def naive_ask(as_ask, l, price):
    """Eq. (4.1) read as a merged ladder: the client's l units, offered on at `price` = rho~ + iota, are inserted into
    the AS ask ladder after its first z_{i-1} units, z_i the smallest size whose AS depth exceeds the price, and each
    size's depth is the VWAP of its first z units. For l = 1 this is the printed formula term by term (with z_0 = 0);
    it also covers l > 1 (the full-amount order), where the printed sums would give negative block sizes. With no such
    size, or no order, the AS depths stand. as_ask: AS ask depths for the sizes Z at one inventory."""
    above = np.nonzero(price < as_ask)[0]
    if l <= 0 or not above.size:
        return as_ask.copy()
    i = above[0]
    zs = np.concatenate([[0], Z])
    cost = np.concatenate([[0.0], Z * as_ask])                # cost of the first z units on the AS ladder
    marginal = np.diff(cost) / np.diff(zs)                       # price of the units of each block
    out = as_ask.copy()
    for j in range(i, Z.size):
        need = Z[j] - zs[i]
        own = min(l, need)
        c, rest, r = cost[i] + own * price, need - own, i
        while rest > 0:
            w = min(rest, zs[r + 1] - zs[r])
            c += w * marginal[r]
            rest -= w
            r += 1
        out[j] = c / Z[j]
    return out


def optimal_policy(sol):
    """Depth tables and take rule of the optimal strategy at t = 0."""
    bid, ask = sol.depths()
    return bid, ask, sol.take.copy(), False


def naive_policy(as_sol, lbar, rho_tilde, iota=IOTA):
    """Algorithm 1: AS bid, the ask of (4.1) while an order rests, take one unit a step while q < 0. as_sol: the
    solution without an internal exchange (NO_ORDER), read at l = 0."""
    as_bid, as_ask = as_sol.depths()
    as_bid, as_ask = as_bid[:, as_sol.col(0)], as_ask[:, as_sol.col(0)]
    nq, nl = as_bid.shape[0], 2 * lbar
    bid = np.repeat(as_bid[:, None, :], nl, axis=1)
    ask = np.repeat(as_ask[:, None, :], nl, axis=1)
    take = np.zeros((nq, nl), dtype=bool)
    q_max = (nq - 1) // 2
    for j in range(nl):
        l = j + 1 - lbar
        if l <= 0:
            continue
        take[:q_max, j] = True                                   # q < 0
        for i in range(nq):
            if np.isfinite(as_ask[i]).all():
                ask[i, j] = naive_ask(as_ask[i], l, rho_tilde + iota)
    return bid, ask, take, True


@njit(cache=True)
def _simulate(seed, n_paths, horizon, step, q_max, lbar, p, mu, nu, rho, bid, ask, take, take_once, z, kappa, lam):
    np.random.seed(seed)
    n_steps = int(round(horizon / step))
    edge = np.zeros(n_paths)
    q2 = np.zeros(n_paths)
    first = np.full(n_paths, np.nan)
    takes = np.zeros(n_paths)
    otc = np.zeros(n_paths)
    for n in range(n_paths):
        q, l = 0, lbar
        for s in range(n_steps):
            while l >= 1 and q < q_max and take[q + q_max, l + lbar - 1]:
                edge[n] -= rho
                q += 1
                l -= 1
                takes[n] += 1
                if np.isnan(first[n]):
                    first[n] = s * step
                if l == 0 and np.random.random() < p:
                    l = lbar
                if take_once:
                    break
            i, j = q + q_max, l + lbar - 1
            for k in range(z.size):
                for side in range(2):
                    d = bid[i, j, k] if side == 0 else ask[i, j, k]
                    u = np.random.random()
                    if d == np.inf or u >= 1.0 - np.exp(-lam[k] * np.exp(-kappa[k] * d) * step):
                        continue
                    dq = z[k] if side == 0 else -z[k]
                    if abs(q + dq) > q_max:
                        continue
                    q += dq
                    edge[n] += z[k] * d
                    otc[n] += z[k]
            if l > 0:
                if np.random.random() < 1.0 - np.exp(-nu * step):
                    l -= lbar
            elif mu > 0 and np.random.random() < 1.0 - np.exp(-mu * step):
                l += lbar
            q2[n] += q * q * step
    return edge, q2, first, takes, otc


def simulate(policy, algo, rho, n_paths=5000, seed=1, horizon=T, step=STEP, q_max=30):
    """Monte Carlo of one strategy (optimal_policy or naive_policy output) against one client algorithm."""
    lbar, p, mu, nu = ALGOS[algo] if isinstance(algo, str) else algo
    bid, ask, take, once = policy
    edge, q2, first, takes, otc = _simulate(seed, n_paths, horizon, step, q_max, lbar, p, mu, nu, rho, bid, ask,
                                            take, once, Z, KAPPA, LAM)
    return dict(edge=edge, q2=q2, first=first, takes=takes, otc=otc)
