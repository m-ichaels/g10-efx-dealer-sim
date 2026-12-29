"""The desk simulator: one event loop that every policy runs through (compiled with numba).

On each 100 ms grid row: the desk's currency positions are revalued at the real mids; last-look trades whose hold has
ended are checked and filled or rejected; new requests are quoted (the desk prices off the mid it saw `lat` rows ago)
and hit when their pre-drawn uniform falls under the client's hit probability at the quote's markup against the true
mid; and, every `hedge_every` rows, the hedging rule trades currencies against USD at the real half-spread plus
temporary impact eta v^2 / dt. Money is in bp x USD m (USD 100); positions in USD m.

Policy switches: skew (quote off the quadratic value function, or symmetric), mode (0 the optimal hedge with its dead
zone, 1 flatten a currency when it passes `limit`, 2 back-to-back: offset every fill at once), the
adverse-selection shift mu per request, and last look per request (hold `hold` rows, symmetric tolerance `tol` bp on
the move from the desk's reference mid; the request's information is not used while it is held).
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _w_exp(y):
    """W(exp(y)), the principal Lambert W of e^y, without overflow."""
    if y > 30.0:
        w = y - np.log(y)
        for _ in range(50):
            step = (w + np.log(w) - y) / (1.0 + 1.0 / w)
            w -= step
            if abs(step) <= 1e-15 * w:
                break
        return w
    x = np.exp(y)
    w = np.log1p(x)
    for _ in range(100):
        ew = np.exp(w)
        f = w * ew - x
        step = f / (ew * (w + 1.0) - (w + 2.0) * f / (2.0 * w + 2.0))
        w -= step
        if abs(step) <= 1e-15 * (1.0 + abs(w)):
            break
    return w


@njit(cache=True)
def _mid(value, g, bi, qi):
    vb = value[g, bi] if bi >= 0 else 1.0
    vq = value[g, qi] if qi >= 0 else 1.0
    return vb / vq


@njit(cache=True)
def _hedge(q, i, v, psi_gi, eta_i, dt_h, acc):
    q[i] += v
    acc[0] += psi_gi * abs(v)
    acc[1] += eta_i * v * v / dt_h
    acc[2] += abs(v)


@njit(cache=True)
def _fill(q, value, psi, eta, g, bi, qi, s, z, price, mode, dt_h, acc):
    """The client trades z (USD m of the base at mid) at `price`: the desk delivers the base and receives
    z * price / mid of quote-currency value, so the markup sits in the quote currency (or in USD cash)."""
    m = _mid(value, g, bi, qi)
    if bi >= 0:
        q[bi] -= s * z
    if qi >= 0:
        q[qi] += s * z * price / m
    if mode == 2:
        if bi >= 0:
            _hedge(q, bi, s * z, psi[g, bi], eta[bi], dt_h, acc)
        if qi >= 0:
            _hedge(q, qi, -s * z * price / m, psi[g, qi], eta[qi], dt_h, acc)
    return s * (price / m - 1.0) * 1e4 * z


@njit(cache=True)
def run(value, psi, row, pair, side, z, u, alpha_d, beta_d, alpha_t, beta_t, mu, ll, tol, pair_base, pair_quote,
        a, b, eta, skew, mode, limit, hedge_every, lat, hold, step_s, snap_every):
    n_rows, d = value.shape
    n = row.size
    q = np.zeros(d)
    status = np.zeros(n, np.int8)                  # 0 not hit, 1 filled, 2 rejected at last look
    delta = np.zeros(n)
    price = np.zeros(n)
    ref = np.zeros(n)
    exec_row = np.full(n, -1, np.int64)
    pnl = np.zeros(n)                              # spread P&L of fills; for rejects, what the fill would have made
    pend = np.empty(n, np.int64)
    head, tail = 0, 0
    acc = np.zeros(3)                              # hedge half-spread cost, hedge impact cost, hedge volume
    spread, inv = 0.0, 0.0
    n_snap = (n_rows - 1) // snap_every + 1
    snap_q = np.zeros((n_snap, d))
    snap_pnl = np.zeros((n_snap, 4))
    dt_h = hedge_every * step_s
    vh = np.zeros(d)
    ev = 0
    for g in range(n_rows):
        if g > 0:
            for i in range(d):
                ratio = value[g, i] / value[g - 1, i]
                inv += q[i] * (ratio - 1.0) * 1e4
                q[i] *= ratio
        while head < tail and exec_row[pend[head]] <= g:
            k = pend[head]
            head += 1
            bi, qi = pair_base[pair[k]], pair_quote[pair[k]]
            m = _mid(value, g, bi, qi)
            if abs(m / ref[k] - 1.0) * 1e4 > tol[k]:
                status[k] = 2
                pnl[k] = side[k] * (price[k] / m - 1.0) * 1e4 * z[k]
            else:
                status[k] = 1
                pnl[k] = _fill(q, value, psi, eta, g, bi, qi, side[k], z[k], price[k], mode, dt_h, acc)
                spread += pnl[k]
        while ev < n and row[ev] == g:
            k = ev
            ev += 1
            bi, qi = pair_base[pair[k]], pair_quote[pair[k]]
            s, zz = side[k], z[k]
            p = 0.0
            if skew:
                vaq, vav, vb = 0.0, 0.0, 0.0
                if bi >= 0:
                    aq = 0.0
                    for j in range(d):
                        aq += a[bi, j] * q[j]
                    vaq -= s * zz * aq
                    vb -= s * zz * b[bi]
                    vav += zz * zz * a[bi, bi]
                if qi >= 0:
                    aq = 0.0
                    for j in range(d):
                        aq += a[qi, j] * q[j]
                    vaq += s * zz * aq
                    vb += s * zz * b[qi]
                    vav += zz * zz * a[qi, qi]
                if bi >= 0 and qi >= 0:
                    vav -= 2.0 * zz * zz * a[bi, qi]
                p = (2.0 * vaq + vav + vb) / zz
            x = p + mu[k]
            dl = x + (1.0 + _w_exp(-(1.0 + alpha_d[k] + beta_d[k] * x))) / beta_d[k]
            r = _mid(value, max(g - lat, 0), bi, qi)
            price[k] = r * (1.0 + s * dl * 1e-4)
            ref[k] = r
            delta[k] = dl
            d_eff = s * (price[k] / _mid(value, g, bi, qi) - 1.0) * 1e4
            if u[k] < 1.0 / (1.0 + np.exp(alpha_t[k] + beta_t[k] * d_eff)):
                if ll[k]:
                    exec_row[k] = g + hold
                    pend[tail] = k
                    tail += 1
                else:
                    exec_row[k] = g
                    status[k] = 1
                    pnl[k] = _fill(q, value, psi, eta, g, bi, qi, s, zz, price[k], mode, dt_h, acc)
                    spread += pnl[k]
        if g % hedge_every == 0:
            if mode == 0:
                # the hedge v maximises theta(q + v) - sum psi |v| - sum eta v^2 / dt (coordinate descent, convex): the
                # discrete-time form of xi* that tends to xi* dt as dt -> 0 and cannot overshoot
                for i in range(d):
                    vh[i] = 0.0
                for _ in range(50):
                    change = 0.0
                    for i in range(d):
                        c = 0.5 * b[i] - a[i, i] * vh[i]
                        for j in range(d):
                            c += a[i, j] * (q[j] + vh[j])
                        x = abs(c) - 0.5 * psi[g, i]
                        new = -np.sign(c) * x / (a[i, i] + eta[i] / dt_h) if x > 0.0 else 0.0
                        change = max(change, abs(new - vh[i]))
                        vh[i] = new
                    if change < 1e-10:
                        break
                for i in range(d):
                    if vh[i] != 0.0:
                        _hedge(q, i, vh[i], psi[g, i], eta[i], dt_h, acc)
            elif mode == 1:
                for i in range(d):
                    if abs(q[i]) > limit:
                        _hedge(q, i, -q[i], psi[g, i], eta[i], dt_h, acc)
        if g % snap_every == 0:
            j = g // snap_every
            snap_q[j] = q
            snap_pnl[j, 0] = spread
            snap_pnl[j, 1] = inv
            snap_pnl[j, 2] = -acc[0]
            snap_pnl[j, 3] = -acc[1]
    return status, delta, exec_row, pnl, snap_q, snap_pnl, spread, inv, acc[0], acc[1], acc[2], q
