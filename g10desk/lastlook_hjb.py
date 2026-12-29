"""F5 (C5 in full): the fair last-look protocol of arXiv:2603.07752 (Barzykin, "Dynamic slippage control and rejection
feedback in spot FX market making", v1, Section 3.1) with the quote and the slippage tolerance chosen together for
each request from the value function, rejections feeding back into flow through each tier's rejection score.

Request level (eqs. 44-50). A hit request of size z, shadow price p and continuation loss J <= 0 of a rejection, whose
sign-adjusted latency move Y ~ N(m, nu^2) favours the desk when positive, is rejected if Y < -eps, accepted on-rate if
|Y| <= eps and accepted with the move beyond eps rebated if Y > eps, so its expected increment is
    G(delta, eps; p, J) = J Phi(a) + z (delta - p) B + z C,   a = (-eps - m) / nu,  b = (eps - m) / nu,
    B = 1 - Phi(a),  C = m (Phi(b) - Phi(a)) + nu (phi(a) - phi(b)) + eps (1 - Phi(b)),
and the desk maximises f(delta) G over delta and eps >= 0 (eq. 50 with the desk's logistic hit curve f in place of
the paper's exponential intensity). For fixed delta, dG/deps = (phi(a) / nu) (z (delta - p - eps) - J) + z (1 - Phi(b)),
which falls through zero once; the inner optimum is found by bisection on it, the outer by golden section on delta.

Reputation (eqs. 5-6, 20). Each tier's score R moves to (1 - rho) R on an acceptance and (1 - rho) R + rho on a
rejection, and its flow is scaled by g(R) = exp(-rho_g R). The desk's value separates into its multi-currency inventory
value (C3's quadratic rule) and, per tier, a value W(R) of its future flow: the paper's reduced HJB (eq. 20) restricted
to R, with each request priced at its zero-inventory shadow price, solved as an ergodic problem by policy iteration on
an R grid. A request then carries p = p_inventory + mu + (W(R) - W(R_acc)) / z and J = W(R_rej) - W(R). The paper's
own adiabatic argument (R slow, its Section 2.3) supports the separation; here R's dynamics are kept in full.
"""
import math

import numpy as np
from numba import njit

N_R = 41                    # rejection-score grid on [0, 1]
GOLD = 0.5 * (math.sqrt(5.0) - 1.0)


@njit(cache=True)
def _phi(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


@njit(cache=True)
def _cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


@njit(cache=True)
def increment(delta, eps, p, j, z, m, nu):
    """G(delta, eps; p, J) of eq. 48."""
    a = (-eps - m) / nu
    b = (eps - m) / nu
    pa, pb = _cdf(a), _cdf(b)
    c = m * (pb - pa) + nu * (_phi(a) - _phi(b)) + eps * (1.0 - pb)
    return j * pa + z * (delta - p) * (1.0 - pa) + z * c


@njit(cache=True)
def best_eps(delta, p, j, z, m, nu):
    """argmax over eps >= 0 of G (bisection on dG/deps)."""
    def slope(e):
        a = (-e - m) / nu
        b = (e - m) / nu
        return _phi(a) / nu * (z * (delta - p - e) - j) + z * (1.0 - _cdf(b))
    if slope(0.0) <= 0.0:
        return 0.0
    hi = max(delta - p, 0.0) + 10.0 * nu + 1.0
    while slope(hi) > 0.0:
        hi *= 2.0
    lo = 0.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if slope(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit(cache=True)
def _value(delta, alpha, beta, p, j, z, m, nu):
    f = 1.0 / (1.0 + math.exp(min(alpha + beta * delta, 700.0)))
    e = best_eps(delta, p, j, z, m, nu)
    return f * increment(delta, e, p, j, z, m, nu), e


@njit(cache=True)
def best_quote(alpha, beta, p, j, z, m, nu):
    """(delta*, eps*, f(delta*) G*): the quote and tolerance that maximise f(delta) G(delta, eps) (eq. 50), golden section
    on delta over a bracket wide enough for the logistic curve and the latency option."""
    lo = p + j / z - 10.0 * nu - 2.0 / beta - abs(m)
    hi = p + 20.0 / beta + 10.0 * nu + abs(m)
    x1 = hi - GOLD * (hi - lo)
    x2 = lo + GOLD * (hi - lo)
    f1, _ = _value(x1, alpha, beta, p, j, z, m, nu)
    f2, _ = _value(x2, alpha, beta, p, j, z, m, nu)
    for _ in range(90):
        if f1 < f2:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + GOLD * (hi - lo)
            f2, _ = _value(x2, alpha, beta, p, j, z, m, nu)
        else:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - GOLD * (hi - lo)
            f1, _ = _value(x1, alpha, beta, p, j, z, m, nu)
    d = 0.5 * (lo + hi)
    v, e = _value(d, alpha, beta, p, j, z, m, nu)
    return d, e, v


@njit(cache=True)
def _interp_r(w, r):
    pos = r * (w.size - 1)
    i = min(int(pos), w.size - 2)
    f = pos - i
    return w[i] * (1.0 - f) + w[i + 1] * f


@njit(cache=True)
def _policy_step(w, lam, alpha, beta, pbar, z, m, nu, rho, rho_g, rate_acc, rate_rej, reward):
    """For each R node: the requests' optimal (delta, eps) given W, their acceptance and rejection rates (to R_acc and
    R_rej) and the expected reward excluding the value changes (the margin of eq. 48 with J = 0 and p = pbar)."""
    nr = w.size
    for ir in range(nr):
        r = ir / (nr - 1.0)
        g = math.exp(-rho_g * r)
        ra = (1.0 - rho) * r
        rj = (1.0 - rho) * r + rho
        wa, wj, w0 = _interp_r(w, ra), _interp_r(w, rj), w[ir]
        acc, rej, rew = 0.0, 0.0, 0.0
        for k in range(lam.size):
            p = pbar[k] + (w0 - wa) / z[k]
            j = wj - w0
            d, e, _ = best_quote(alpha[k], beta[k], p, j, z[k], m[k], nu[k])
            f = 1.0 / (1.0 + math.exp(min(alpha[k] + beta[k] * d, 700.0)))
            a = (-e - m[k]) / nu[k]
            pa = _cdf(a)
            rate = g * lam[k] * f
            acc += rate * (1.0 - pa)
            rej += rate * pa
            rew += rate * increment(d, e, pbar[k], 0.0, z[k], m[k], nu[k])
        rate_acc[ir], rate_rej[ir], reward[ir] = acc, rej, rew


def reputation_value(lam, alpha, beta, pbar, z, m, nu, rho, rho_g, max_iter=50, tol=1e-10):
    """W(R) on N_R nodes of [0, 1] (W(0) = 0) and the average reward rate, by policy iteration on the ergodic equation
        avg = reward(R) + acc(R) (W(R_acc) - W(R)) + rej(R) (W(R_rej) - W(R)),
    jumps to R_acc and R_rej split linearly between grid nodes."""
    nr = N_R
    w = np.zeros(nr)
    grid = np.linspace(0.0, 1.0, nr)
    acc, rej, rew = np.zeros(nr), np.zeros(nr), np.zeros(nr)
    avg = 0.0
    for it in range(max_iter):
        _policy_step(w, lam, alpha, beta, pbar, z, m, nu, rho, rho_g, acc, rej, rew)
        a_mat = np.zeros((nr + 1, nr + 1))                    # unknowns W(0..nr-1), avg; equation rows, then W(0) = 0
        for ir, r in enumerate(grid):
            for target, rate in (((1.0 - rho) * r, acc[ir]), ((1.0 - rho) * r + rho, rej[ir])):
                pos = target * (nr - 1)
                i = min(int(pos), nr - 2)
                f = pos - i
                a_mat[ir, i] += rate * (1.0 - f)
                a_mat[ir, i + 1] += rate * f
                a_mat[ir, ir] -= rate
            a_mat[ir, nr] = -1.0
        a_mat[nr, 0] = 1.0
        sol = np.linalg.solve(a_mat, -np.append(rew, 0.0))
        new_w, avg = sol[:nr], sol[nr]
        change = np.abs(new_w - w).max()
        w = new_w
        if change < tol:
            break
    return w, avg, it + 1
