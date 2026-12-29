"""M9 in full: the numerical HJB with skew readers of the fxmm engine (github.com/m-ichaels/fx-skew-internalisation, commit a125ab5,
include/fxmm/quoters.hpp, HJBQuoter::solve), ported line for line: relative value iteration on an inventory grid with
the logistic pricing ladder, running penalty gamma sigma^2 q^2 / 2, hedging cost psi |h| + eta h^2 with permanent impact
kappa, tier drifts (adverse selection) and readers, whose intensity on the side that worsens the dealer's position is
scaled up, and on the other side down, by rho |skew| / (s_ref Q), the skew read from the bid and ask shown to them, so
the dealer chooses the readers' bid and ask jointly. s_ref is the closed-form slope of the quadratic-Hamiltonian quoter
without adverse selection (QHQuoter, with each tier's exponential fit of its logistic curve on [0, 2] pips).

Units as fxmm: prices in pips, sizes in millions, time in seconds. `FXMM_TIERS` and `FXMM_MARKET` are fxmm's defaults
(ClientConfig::defaults, MarketParams)."""
import math

import numpy as np
from numba import njit

# name, lambda (per second per side), sizes, size weights, alpha, beta, mu (pips per M), tau, reader, rho
FXMM_TIERS = (("informed", 0.020, (1, 5, 10), (0.4, 0.4, 0.2), -1.0, 6.0, 0.12, 30.0, False, 0.0),
              ("corporate", 0.030, (1, 3, 10), (0.5, 0.4, 0.1), -1.5, 4.0, 0.02, 60.0, False, 0.0),
              ("retail", 0.060, (0.5, 1, 2), (0.5, 0.35, 0.15), -2.0, 3.0, 0.00, 30.0, False, 0.0),
              ("reader", 0.012, (1, 5), (0.6, 0.4), -1.0, 6.0, 0.06, 30.0, True, 3.0))
FXMM_CLIENT_Q = 20.0
FXMM_MARKET = dict(sigma=0.35, gamma=0.02, psi=0.25, eta=0.02, kappa=0.01, Q=30.0, dq=0.5, dt=2.0, hedge_max=10.0,
                   delta_max=3.0, delta_steps=30)


def tier_arrays(tiers=FXMM_TIERS):
    t = len(tiers)
    s_max = max(len(x[2]) for x in tiers)
    sizes, w = np.zeros((t, s_max)), np.zeros((t, s_max))
    n_sizes = np.zeros(t, np.int64)
    for i, x in enumerate(tiers):
        n_sizes[i] = len(x[2])
        sizes[i, :n_sizes[i]] = x[2]
        w[i, :n_sizes[i]] = x[3]
    col = lambda j, dt=float: np.array([x[j] for x in tiers], dtype=dt)
    return dict(lam=col(1), sizes=sizes, size_w=w, n_sizes=n_sizes, alpha=col(4), beta=col(5), mu=col(6),
                reader=col(8, np.bool_), rho=col(9))


def exp_fit(alpha, beta):
    """fxmm Tier::exp_fit: A e^{-k delta} fitted to the logistic on 41 points of [0, 2] pips, least squares in logs."""
    x = 0.05 * np.arange(41)
    y = np.log(np.maximum(1.0 / (1.0 + np.exp(alpha + beta * x)), 1e-12))
    xm, ym = x.mean(), y.mean()
    b = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
    return math.exp(ym - b * xm), -b


def qh_a(ta, mp, adverse=False):
    """fxmm QHQuoter's a: sum_i zbar_i A_i k_i e^{-1} (a + mu_i)^2 = gamma sigma^2 / 2 by 200 bisections."""
    n = ta["lam"].size
    A, k, zbar = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        A[i], k[i] = exp_fit(ta["alpha"][i], ta["beta"][i])
        A[i] *= ta["lam"][i]
        zbar[i] = sum(ta["sizes"][i, j] * ta["size_w"][i, j] for j in range(ta["n_sizes"][i]))
    mu = ta["mu"] if adverse else np.zeros(n)
    target = mp["gamma"] * mp["sigma"] * mp["sigma"] / 2

    def lhs(a):
        s = 0.0
        for i in range(n):
            s += zbar[i] * A[i] * k[i] * math.exp(-1.0) * (a + mu[i]) * (a + mu[i])
        return s
    lo, hi = 0.0, 1.0
    while lhs(hi) < target:
        hi *= 2
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if lhs(m) < target:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


@njit(cache=True)
def _idx(q, Q, dq, n):
    m = int(math.floor((q + Q) / dq + 0.5))
    return min(max(m, 0), n - 1)


@njit(cache=True)
def _solve(lam, sizes, size_w, n_sizes, alpha, beta, mu_t, reader, rho_t, client_q, sigma, gamma, psi, eta, kappa, Q, dq,
           dt, hedge_max, delta_max, delta_steps, s_ref, adverse, readers, hedging, max_iter, tol):
    n = int(round(2 * Q / dq)) + 1
    qgrid = np.empty(n)
    for i in range(n):
        qgrid[i] = -Q + i * dq
    nt, ns = sizes.shape
    v = np.zeros(n)
    vn = np.zeros(n)
    pol_h = np.zeros(n)
    cand_bid = np.full((n, nt, ns), 0.5)
    cand_ask = np.full((n, nt, ns), 0.5)
    trade = np.zeros(n)
    dgrid = np.empty(delta_steps + 1)
    for st in range(delta_steps + 1):
        dgrid[st] = delta_max * st / delta_steps
    hsteps = int(round(hedge_max / dq))
    s2 = sigma * sigma
    w_cap = 0.0
    for i in range(nt):
        w_cap = max(w_cap, lam[i] * dt)
    w_cap = max(1.0, 0.5 / max(w_cap, 1e-9))
    iters = 0
    rho = 0.0
    while iters < max_iter:
        for m in range(n):
            q = qgrid[m]
            acc = 0.0
            for i in range(nt):
                for j in range(n_sizes[i]):
                    z = sizes[i, j]
                    lz = lam[i] * size_w[i, j]
                    mu = mu_t[i] if adverse else 0.0
                    okb = q + z <= Q + 1e-9
                    oka = q - z >= -Q - 1e-9
                    cb = v[_idx(q + z, Q, dq, n)] - v[m] - (q + z) * mu * z if okb else 0.0
                    ca = v[_idx(q - z, Q, dq, n)] - v[m] + (q - z) * mu * z if oka else 0.0
                    bb, ba, bv = delta_max, delta_max, -1e300
                    if reader[i] and readers:
                        for db in dgrid:
                            for da in dgrid:
                                mag = abs(0.5 * (db - da)) / s_ref
                                r = rho_t[i] * mag / client_q
                                if q > 0:
                                    wsell = min(w_cap, 1 + r)
                                else:
                                    wsell = max(0.0, 1 - r)
                                if q < 0:
                                    wbuy = min(w_cap, 1 + r)
                                else:
                                    wbuy = max(0.0, 1 - r)
                                if q == 0:
                                    wsell = 1.0
                                    wbuy = 1.0
                                val = 0.0
                                if okb:
                                    val += lz * (1.0 / (1.0 + math.exp(alpha[i] + beta[i] * db))) * wsell * dt * (z * db + cb)
                                if oka:
                                    val += lz * (1.0 / (1.0 + math.exp(alpha[i] + beta[i] * da))) * wbuy * dt * (z * da + ca)
                                if val > bv:
                                    bv, bb, ba = val, db, da
                        if not okb:
                            bb = delta_max
                        if not oka:
                            ba = delta_max
                    else:
                        vb, va = -1e300, -1e300
                        for d in dgrid:
                            x = lz * (1.0 / (1.0 + math.exp(alpha[i] + beta[i] * d))) * dt
                            if okb:
                                val = x * (z * d + cb)
                                if val > vb:
                                    vb, bb = val, d
                            if oka:
                                val = x * (z * d + ca)
                                if val > va:
                                    va, ba = val, d
                        bv = (vb if okb else 0.0) + (va if oka else 0.0)
                    cand_bid[m, i, j] = bb
                    cand_ask[m, i, j] = ba
                    acc += bv
            trade[m] = acc
        for m in range(n):
            q0 = qgrid[m]
            best, best_h = -1e300, 0.0
            lo = -hsteps if hedging else 0
            hi = hsteps if hedging else 0
            for hs in range(lo, hi + 1):
                h = hs * dq
                q = q0 + h
                if abs(q) > Q + 1e-9:
                    continue
                k = _idx(q, Q, dq, n)
                val = (-(psi * abs(h) + eta * h * h) + q * kappa * h - 0.5 * gamma * s2 * q * q * dt + trade[k] + v[k])
                if val > best:
                    best, best_h = val, h
            vn[m] = best
            pol_h[m] = best_h
        ref = vn[_idx(0.0, Q, dq, n)]
        diff = 0.0
        for m in range(n):
            x = vn[m] - ref
            diff = max(diff, abs(x - v[m]))
            v[m] = x
        rho = ref / dt
        iters += 1
        if diff < tol:
            break
    pol_bid = np.empty((n, nt, ns))
    pol_ask = np.empty((n, nt, ns))
    for m in range(n):
        k = _idx(qgrid[m] + pol_h[m], Q, dq, n)
        pol_bid[m] = cand_bid[k]
        pol_ask[m] = cand_ask[k]
    return qgrid, v, pol_h, pol_bid, pol_ask, rho, iters


def solve(tiers=FXMM_TIERS, mp=FXMM_MARKET, client_q=FXMM_CLIENT_Q, adverse=True, readers=True, hedging=True,
          max_iter=4000, tol=1e-7):
    """fxmm's HJBQuoter (HJB with adverse selection and readers; HJB_noread with readers=False; HJB_2023 with neither)."""
    ta = tier_arrays(tiers)
    s_ref = max(qh_a(ta, mp, adverse=False), 1e-3)
    q, v, h, bid, ask, rho, it = _solve(ta["lam"], ta["sizes"], ta["size_w"], ta["n_sizes"], ta["alpha"], ta["beta"],
                                        ta["mu"], ta["reader"], ta["rho"], client_q, mp["sigma"], mp["gamma"],
                                        mp["psi"], mp["eta"], mp["kappa"], mp["Q"], mp["dq"], mp["dt"],
                                        mp["hedge_max"], mp["delta_max"], mp["delta_steps"], s_ref, adverse, readers,
                                        hedging, max_iter, tol)
    return dict(q=q, v=v, hedge=h, bid=bid, ask=ask, rho=rho, iterations=it, s_ref=s_ref)


def quotes_rows(sol, Q=30.0, dq_grid=0.5):
    """fxmm's `quotes` table: q from -Q to Q in steps of 1 M, the first size bucket's bid and ask of every tier."""
    rows = []
    n = sol["q"].size
    q = -Q
    while q <= Q + 1e-9:
        m = min(max(int(math.floor((q + Q) / dq_grid + 0.5)), 0), n - 1)
        rows.append((q, sol["hedge"][m], sol["bid"][m, :, 0].copy(), sol["ask"][m, :, 0].copy()))
        q += 1.0
    return rows


def skew_slopes(rows, q_max=10.0):
    """Per tier, the least-squares slope (pips per M) of the first bucket's half bid-ask difference, (bid - ask) / 2,
    against inventory for |q| <= q_max."""
    q = np.array([r[0] for r in rows])
    sel = np.abs(q) <= q_max + 1e-9
    skew = np.array([(r[2] - r[3]) / 2 for r in rows])[sel]
    qs = q[sel] - q[sel].mean()
    return (qs[:, None] * (skew - skew.mean(axis=0))).sum(axis=0) / (qs ** 2).sum()
