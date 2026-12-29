"""F6 (C6 in full): the HJB of arXiv:2601.13421 (Barzykin, "Market Making and Transient Impact in Spot FX", v2),
eq. 11, solved numerically on an (inventory, impact state) grid, one currency at a time, as the paper's model is
one currency pair:
    0 = dV/dt - beta x (q + dV/dx) - gamma sigma^2 q^2 / 2 + H_E(p_E) + sum_k lambda_k z_k H_k(D_k V),
    H_E(p) = (|p| - psi)_+^2 / (4 eta),  p_E = k (q + dV/dx) + dV/dq,  v* = sign(p_E) (|p_E| - psi)_+ / (2 eta).
The paper reads its controls at time 0 of a long horizon; here the stationary problem is solved directly, by policy
iteration (Howard) on the upwind discretisation with a discount rate of 1e-6 a second (negligible against every rate
in the problem) so that each policy's linear system is well posed. The quote Hamiltonian is the exact one of the desk's
logistic hit curves (each request class's H_k(p + mu_k), Lambert W), not the second-order expansion of the closed
form (eqs. 16-19), and the execution Hamiltonian is kept (the closed form drops it, the paper's footnote 6).

Per policy (speed u and quotes at each node): the drifts dq = u dt and dx = (-beta x + k u) dt are upwind
differences (reflecting at the edges of the impact grid), the requests jump to q + c at their fill rates (a jump
between nodes splits linearly; targets beyond the inventory grid are held at its edge, far from where the desk
operates), and the reward is q (-beta x + k u) - L(u) - gamma sigma^2 q^2 / 2 plus the requests' expected margin.
Requests of currency i are its legs: a USD pair's request moves it by its size, a cross's by its size in each leg
(positions in USD value); the other leg of a cross enters through its shadow price at the other currency's mean state
(q = 0, x = 0), iterated across currencies from the closed-form multi-currency solution.

The comparator ("temporary impact only") solves the same equation with k = 0: x never moves, and the solution is the
paper's baseline (eq. 1) with the execution Hamiltonian.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from g10desk import theory

DQ = 1.0                    # USD m, inventory grid step
Q_MAX = 150.0
NX = 15
P_MAX, NP = 100.0, 8001     # bp: the tabulated quote Hamiltonians' range and points
DISCOUNT = 1e-6             # 1 / s
MAX_ITER = 40
TOL_SPEED = 1e-6            # USD m / s: policy iteration stops when no speed moves more (the solve's rounding is ~3e-7)
TOL_VALUE = 1e-6            # bp x USD m


def legs(classes):
    """Per request class, the legs (currency, inventory change in USD m) it moves."""
    return [[(i, float(v[i])) for i in np.flatnonzero(v)] for v in classes["v"]]


def lambertw_exp(y):
    """W(exp(y)) without forming exp(y): theory.lambertw below y = 20, above it Newton on w + log w = y from
    y - log y (exact to rounding in three steps)."""
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    small = y <= 20.0
    out[small] = theory.lambertw(np.exp(y[small]))
    yb = y[~small]
    w = yb - np.log(yb)
    for _ in range(4):
        w = w - (w + np.log(w) - yb) / (1 + 1 / w)
    out[~small] = w
    return out


def hamiltonian(p, alpha, beta):
    """theory.hamiltonian's H and H' (H(p) = sup_delta f(delta)(delta - p) for f = 1 / (1 + exp(alpha + beta delta)))
    for any p, however negative."""
    w = lambertw_exp(-(1 + alpha + beta * np.asarray(p, dtype=float)))
    return w / beta, -w / (1 + w)


def tables(classes, ccy, other_p, p_grid):
    """For currency `ccy`: the distinct leg changes c (USD m, signed) and, for each, on p_grid,
    Hc(p) = sum_k lambda_k z_k H_k(p + mu_k + o_k) and its derivative, over the classes moving ccy by c, with o_k the
    other leg's shadow price for a cross (other_p[k]; 0 for a USD pair)."""
    by_change = {}
    for k, lg in enumerate(legs(classes)):
        for i, dv in lg:
            if i == ccy:
                by_change.setdefault(dv, []).append(k)
    changes = np.array(sorted(by_change))
    h = np.zeros((changes.size, p_grid.size))
    dh = np.zeros_like(h)
    for j, c in enumerate(changes):
        for k in by_change[c]:
            hk, dhk = hamiltonian(p_grid + classes["mu"][k] + other_p[k], classes["alpha"][k], classes["beta"][k])
            h[j] += classes["lam"][k] * classes["z"][k] * hk
            dh[j] += classes["lam"][k] * classes["z"][k] * dhk
    return changes, h, dh


def _interp(table, p_grid, p):
    """Linear interpolation on p_grid, extended linearly below it and flat above (H vanishes for large p)."""
    p0, dp = p_grid[0], p_grid[1] - p_grid[0]
    pos = np.clip((p - p0) / dp, 0.0, p_grid.size - 1.000001)
    j = pos.astype(int)
    f = pos - j
    out = table[..., j] * (1 - f) + table[..., j + 1] * f
    below = p < p0
    if below.any():
        slope = (table[..., 1] - table[..., 0]) / dp
        out = np.where(below, table[..., 0] + slope * (p - p0), out)
    return out


class Grid:
    def __init__(self, k, x_max):
        self.q = np.arange(-Q_MAX, Q_MAX + DQ / 2, DQ)
        self.nx = NX if k > 0 else 1
        self.x = np.linspace(-x_max, x_max, self.nx) if self.nx > 1 else np.zeros(1)
        self.dx = self.x[1] - self.x[0] if self.nx > 1 else 1.0
        self.nq = self.q.size
        self.n = self.nq * self.nx
        self.Q, self.X = np.meshgrid(self.q, self.x, indexing="ij")          # (nq, nx)

    def idx(self, iq, ix):
        return iq * self.nx + ix


def _jump_targets(g, c):
    """For a change of c (USD m): the two target nodes in q (clamped to the grid) and the weight of the upper one."""
    pos = np.clip((g.q + c - g.q[0]) / DQ, 0.0, g.nq - 1.0)
    lo = np.minimum(np.floor(pos).astype(int), g.nq - 2)
    return lo, lo + 1, pos - lo


def _shadow(v, g, c, targets):
    lo, hi, w = targets
    vt = v[lo] * (1 - w)[:, None] + v[hi] * w[:, None]
    return (v - vt) / abs(c)


def _diffs(v, step, axis):
    """Forward and backward differences along `axis`, NaN where they would leave the grid."""
    f = np.full_like(v, np.nan)
    b = np.full_like(v, np.nan)
    d = np.diff(v, axis=axis) / step
    if axis == 0:
        f[:-1], b[1:] = d, d
    else:
        f[:, :-1], b[:, 1:] = d, d
    return f, b


def _speed(v, g, k, psi, eta, beta):
    """The execution speed (eq. 15) that maximises the upwind-discretised Hamiltonian
        u Dq V + (-beta x + k u) Dx V + k u q - psi |u| - eta u^2,
    Dq forward when buying and backward when selling, Dx forward when the impact state rises and backward when it
    falls: in each of the four regions the objective is a concave quadratic in u, maximised in closed form on the
    region's interval; the best region wins. Drift out of the grid is not allowed. Without impact (one x node) Dx is 0.
    Returns the speed."""
    fq, bq = _diffs(v, DQ, 0)
    if g.nx > 1:
        fx, bx = _diffs(v, g.dx, 1)
        thresh = beta * g.X / k                          # u above it: the impact state rises
    else:
        fx = bx = np.zeros_like(v)
        thresh = np.full_like(v, -np.inf)
    best_u = np.zeros_like(v)
    best = np.full_like(v, -np.inf)
    for dq_, sgn in ((fq, 1.0), (bq, -1.0)):
        for dx_, rising in ((fx, True), (bx, False)):
            if g.nx == 1 and not rising:
                continue
            p = dq_ + k * (g.Q + dx_)
            lo = np.where(sgn > 0, 0.0, -np.inf)
            hi = np.where(sgn > 0, np.inf, 0.0)
            if g.nx > 1:
                lo = np.maximum(lo, np.where(rising, thresh, -np.inf))
                hi = np.minimum(hi, np.where(rising, np.inf, thresh))
            u = np.clip((p - sgn * psi) / (2 * eta), lo, hi)
            obj = u * p - psi * np.abs(u) - eta * u * u + (-beta * g.X) * dx_
            ok = np.isfinite(obj) & (lo <= hi)
            take = ok & (obj > best)
            best_u = np.where(take, u, best_u)
            best = np.where(take, obj, best)
    return best_u


def solve_currency(changes, h, dh, p_grid, sigma2, gamma, k, beta, psi, eta, x_max, v0=None):
    """Policy iteration for one currency. Returns dict(v (nq, nx) normalised to V(0, 0) = 0, speed, q, x, iterations)."""
    g = Grid(k, x_max)
    targets = [_jump_targets(g, c) for c in changes]
    v = np.zeros((g.nq, g.nx)) if v0 is None else v0(g)
    iq_all, ix_all = np.meshgrid(np.arange(g.nq), np.arange(g.nx), indexing="ij")
    me = g.idx(iq_all, ix_all).ravel()
    for it in range(1, MAX_ITER + 1):
        u = _speed(v, g, k, psi, eta, beta)
        rows, cols, vals = [], [], []
        rate_out = np.full((g.nq, g.nx), DISCOUNT)
        reward = g.Q * (-beta * g.X + k * u) - (psi * np.abs(u) + eta * u * u) - gamma * sigma2 / 2 * g.Q ** 2
        # inventory drift (upwind)
        up = np.clip(iq_all + np.where(u > 0, 1, -1), 0, g.nq - 1)
        ru = np.abs(u) / DQ * (up != iq_all)
        rows.append(me), cols.append(g.idx(up, ix_all).ravel()), vals.append(-ru.ravel())
        rate_out += ru
        if g.nx > 1:
            w = -beta * g.X + k * u
            ux = np.clip(ix_all + np.where(w > 0, 1, -1), 0, g.nx - 1)
            rx = np.abs(w) / g.dx * (ux != ix_all)
            rows.append(me), cols.append(g.idx(iq_all, ux).ravel()), vals.append(-rx.ravel())
            rate_out += rx
        for j, c in enumerate(changes):
            p = _shadow(v, g, c, targets[j])
            hval = _interp(h[j], p_grid, p)
            dhval = _interp(dh[j], p_grid, p)
            reward += hval - dhval * p                                # the margin at the quote for shadow price p
            rate = -dhval / abs(c)                                     # fill rate of these requests
            lo, hi, wt = targets[j]
            for tgt, wgt in ((lo, 1 - wt), (hi, wt)):
                rr = rate * wgt[:, None]
                rows.append(me), cols.append(g.idx(tgt[:, None] + 0 * ix_all, ix_all).ravel()), vals.append(-rr.ravel())
            rate_out += rate
        rows.append(me), cols.append(me), vals.append(rate_out.ravel())
        a = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(g.n, g.n))
        v_new = spla.spsolve(a.tocsc(), reward.ravel()).reshape(g.nq, g.nx)
        v_new -= v_new[g.nq // 2, g.nx // 2]
        change = np.abs(v_new - v).max()
        v = v_new
        u_new = _speed(v, g, k, psi, eta, beta)
        if np.abs(u_new - u).max() <= TOL_SPEED and change <= TOL_VALUE:
            break
    return dict(v=v, speed=_speed(v, g, k, psi, eta, beta), q=g.q, x=g.x, iterations=it,
                converged=bool(it < MAX_ITER))


def solve_desk(classes, sigma, eta, psi, gamma, kappa, beta, x_max, passes=2):
    """Per currency, the numerical solution (`solve_currency`); the crosses' other legs priced at the other currency's
    mean state, starting from the closed-form multi-currency solution's shadow prices, `passes` times."""
    d = sigma.shape[0]
    p_grid = np.linspace(-P_MAX, P_MAX, NP)
    a_s, b_s = theory.riccati(classes, sigma, eta, gamma)
    lg = legs(classes)

    def other(ccy, shadow):
        o = np.zeros(len(lg))
        for k, l in enumerate(lg):
            for i, dv in l:
                if i != ccy:
                    o[k] += shadow(i, dv) / classes["z"][k]
        return o

    def closed(i, dv):                                                  # V(0) - V(dv) of the quadratic solution
        return a_s[i, i] * dv * dv + b_s[i] * dv

    shadow, sols = closed, None
    for _ in range(passes):
        sols = []
        for i in range(d):
            changes, h, dh = tables(classes, i, other(i, shadow), p_grid)
            init = (lambda g, i=i: -a_s[i, i] * g.Q ** 2 - b_s[i] * g.Q)
            sols.append(solve_currency(changes, h, dh, p_grid, sigma[i, i], gamma, kappa[i], beta, psi[i], eta[i],
                                       x_max[i], v0=init))

        def shadow(i, dv, sols=sols):
            s = sols[i]
            j0, ix = s["v"].shape[0] // 2, s["v"].shape[1] // 2
            return s["v"][j0, ix] - np.interp(dv, s["q"], s["v"][:, ix])
    return sols
