"""M8 in full: the Volterra-Riccati quoting rule of arXiv:2608.02002 for the multi-currency desk with Hawkes tiers.

With Hawkes flow the quadratic value function's coefficients depend on the expected future flow. Each tier t's
intensity, with exponential kernel (decay beta_t, branching n_t), has the conditional expectation
    E[lambda_t(s + u) | F_s] = lambar_t + (lambda_t(s) - lambar_t) exp(-kappa_t u),   kappa_t = beta_t (1 - n_t),
so tier t's request classes arrive at r_t(u) = 1 + (lambda_t(s) / lambar_t - 1) exp(-kappa_t u) times their mean rates.
Replacing the random future flow by this forecast (the paper's first level) and recomputing from the realised memory
at every decision (its third level, state feedback) turns the desk's HJB into matrix Riccati equations along the
forecast, in calendar time u >= 0 from now:
    dA/du = A M(u) A - (gamma/2) Sigma,
    dB/du = A (c(u) + M(u) B),
    M(u) = N^-1 + sum_t r_t(u) M_t,   M_t = sum_{k in t} 2 a2_k lambar_k v_k v_k' / z_k,
    c(u) = sum_t r_t(u) (c1_t + T_t[A(u)]),   c1_t = sum_{k in t} 2 lambar_k a1_k v_k,
    T_t[A]_i = sum_{k in t} (2 lambar_k a2_k / z_k) v_ki (v_k' A v_k),
integrated backward from a horizon U where the forecast has returned to the mean (r = 1 to within e^-10), started
from the stationary solution there (theory.riccati), to give A(0), B(0): the coefficients the desk quotes and hedges
with now. With every r_t = 1 the rule is the stationary one exactly. The paper's second level (a covariance correction
for intensity uncertainty), its re-centred expansion and its price term are not part of this rule: the desk's flow does
not move prices in this simulation, and the expansion stays at each class's adverse-selection shift as in C3, so that
the comparison with C3 measures the memory alone.
"""
import numpy as np
from numba import njit

from g10desk import theory


def pieces(classes, tier_of, n_tiers, eta, sigma, gamma):
    """The per-tier arrays of the Riccati right-hand side, from the request classes (theory.riccati's input)."""
    lam, z, v = classes["lam"], classes["z"], classes["v"]
    _, a1, a2 = theory.hamiltonian(classes["mu"], classes["alpha"], classes["beta"])
    d = v.shape[1]
    w = 2 * a2 * lam / z
    m_t = np.zeros((n_tiers, d, d))
    c1_t = np.zeros((n_tiers, d))
    t_t = np.zeros((n_tiers, d, d, d))
    for t in range(n_tiers):
        sel = tier_of == t
        vs, ws = v[sel], w[sel]
        m_t[t] = np.einsum("k,ki,kj->ij", ws, vs, vs)
        c1_t[t] = np.einsum("k,ki->i", 2 * lam[sel] * a1[sel], vs)
        t_t[t] = np.einsum("k,ki,kj,kl->ijl", ws, vs, vs, vs)
    a_u, b_u, m = theory.riccati(classes, sigma, eta, gamma, return_m=True)
    omega = float(np.linalg.eigvals(m @ a_u).real.max())       # fastest relaxation of the mean inventory, 1/s
    return dict(m_t=m_t, c1_t=c1_t, t_t=t_t, n_inv=np.diag(1 / np.asarray(eta, float)), h=gamma / 2 * sigma,
                a_u=a_u, b_u=b_u, omega=omega)


def _spectrum(p):
    """Mbar = N^-1 + sum_t M_t, K = A_s Mbar and K = P diag(lambda) P^-1 (real and positive: K is similar to
    A_s^1/2 Mbar A_s^1/2)."""
    m_bar = p["n_inv"] + p["m_t"].sum(0)
    k_mat = p["a_u"] @ m_bar
    lam, vec = np.linalg.eig(k_mat)
    lam, vec = lam.real, vec.real
    return m_bar, k_mat, lam, vec, np.linalg.inv(vec)


def _lyap(f, lam, vec, vinv, nu):
    """X0 with K X0 + X0 K' + nu X0 = -F: X(u) = exp(-nu u) X0 is the solution of X' = K X + X K' + F exp(-nu u)
    that vanishes at u = inf."""
    y = vinv @ f @ vinv.T
    x = -vec @ (y / (lam[:, None] + lam[None, :] + nu)) @ vec.T
    return (x + x.T) / 2


def _t(t3, x):
    """T[X]_i = sum_jl t3_ijl X_jl."""
    return np.einsum("ijl,jl->i", t3, x)


def linear_response(p, kappa):
    """The rule to first order in the forecast deviations eps_t = lambda_t / lambar_t - 1:
        A(0) = A_s + sum_t eps_t W_t,   B(0) = B_s + sum_t eps_t V_t.
    With A = A_s + X and K = A_s Mbar (Mbar = N^-1 + sum_t M_t), the Riccati flow is X' = K X + X K' + F to first order,
    F(u) = sum_t eps_t exp(-kappa_t u) A_s M_t A_s, and X(inf) = 0, so X(u) = sum_t eps_t exp(-kappa_t u) W_t with
        W_t = -P [ (P^-1 A_s M_t A_s P^-T)_ij / (lambda_i + lambda_j + kappa_t) ] P',   K = P diag(lambda) P^-1;
    likewise B = B_s + Y, Y' = K Y + A_s sum_t eps_t exp(-kappa_t u) g_t, g_t = c1_t + T_t[A_s] + M_t B_s + Tsum[W_t]
    (c-bar + Mbar B_s = 0 at the stationary point), so V_t = -(K + kappa_t I)^-1 A_s g_t. The integration is exact
    (closed form) and the stiffness of the hedging term disappears; what is dropped is second order in eps, checked
    against the full Riccati flow in tests/test_vr.py."""
    a_s, b_s = p["a_u"], p["b_u"]
    m_bar, k_mat, lam, vec, vinv = _spectrum(p)
    n_t, d = p["m_t"].shape[0], a_s.shape[0]
    t_sum = p["t_t"].sum(0)
    w = np.zeros((n_t, d, d))
    v = np.zeros((n_t, d))
    for t in range(n_t):
        g = a_s @ p["m_t"][t] @ a_s
        y = vinv @ g @ vinv.T
        w[t] = -vec @ (y / (lam[:, None] + lam[None, :] + kappa[t])) @ vec.T
        w[t] = (w[t] + w[t].T) / 2
        g_t = (p["c1_t"][t] + np.einsum("ijl,jl->i", p["t_t"][t], a_s) + p["m_t"][t] @ b_s
               + np.einsum("ijl,jl->i", t_sum, w[t]))
        v[t] = -np.linalg.solve(k_mat + kappa[t] * np.eye(d), a_s @ g_t)
    return w, v


def quadratic_response(p, kappa, w, v):
    """The rule's second-order terms in the forecast deviations:
        A(0) = A_s + sum_t eps_t W_t + sum_ts eps_t eps_s W2[t, s],   B(0) = B_s + sum_t eps_t V_t + sum_ts eps_t eps_s V2[t, s].
    With z_t(u) = eps_t exp(-kappa_t u) and the first-order flows X1 = sum_t z_t W_t, Y1 = sum_t z_t V_t
    (linear_response), the second-order parts of the Riccati flow obey
        X2' = K X2 + X2 K' + X1 Mbar X1 + sum_t z_t (X1 M_t A_s + A_s M_t X1),
        Y2' = K Y2 + A_s Tsum[X2] + A_s sum_t z_t (T_t[X1] + M_t Y1) + X1 (sum_t z_t g_t + Tsum[X1] + Mbar Y1),
    g_t = c1_t + T_t[A_s] + M_t B_s. Every forcing term is a product of two of the exponentials, so X2 and Y2 are sums
    of exp(-(kappa_t + kappa_s) u) terms in closed form. What is dropped is third order (tests/test_vr.py)."""
    a_s, b_s = p["a_u"], p["b_u"]
    m_bar, k_mat, lam, vec, vinv = _spectrum(p)
    m_t, t_t = p["m_t"], p["t_t"]
    t_sum = t_t.sum(0)
    n_t, d = m_t.shape[0], a_s.shape[0]
    g0 = [p["c1_t"][t] + _t(t_t[t], a_s) + m_t[t] @ b_s for t in range(n_t)]

    def fa(t, s):                                       # X2's forcing, coefficient of eps_t eps_s
        return w[t] @ m_bar @ w[s] + w[s] @ m_t[t] @ a_s + a_s @ m_t[t] @ w[s]

    w2 = np.zeros((n_t, n_t, d, d))
    v2 = np.zeros((n_t, n_t, d))
    for t in range(n_t):
        for s in range(n_t):
            w2[t, s] = _lyap((fa(t, s) + fa(s, t)) / 2, lam, vec, vinv, kappa[t] + kappa[s])

    def fb(t, s):                                       # Y2's forcing, coefficient of eps_t eps_s
        return (a_s @ (_t(t_sum, w2[t, s]) + _t(t_t[t], w[s]) + m_t[t] @ v[s])
                + w[t] @ (g0[s] + _t(t_sum, w[s]) + m_bar @ v[s]))

    for t in range(n_t):
        for s in range(n_t):
            v2[t, s] = -np.linalg.solve(k_mat + (kappa[t] + kappa[s]) * np.eye(d), (fb(t, s) + fb(s, t)) / 2)
    return w2, v2


def _e2(x, c, kappa, m):
    """E[I_x(u) I_c(u)] per unit of s_m exp(-m kappa u), for I_a(u) = int_u^inf exp(-a (w - u)) z(w) dw and a zero-mean
    deviation z with Cov(z(u), z(w)) = var(min(u, w)) exp(-kappa |u - w|), var(u) = sum_m s_m exp(-m kappa u)."""
    return (1 / (x + c + m * kappa)) * (1 / (x + kappa) + 1 / (c + kappa))


def _e2_divided(x, b, a, kappa, m):
    """(_e2(x, b) - _e2(x, a)) / (a - b), its limit -d_e2/dc at c = b where a and b (nearly) coincide."""
    diff = a - b
    near = np.abs(diff) < 1e-9 * (a + b)
    quot = (_e2(x, b, kappa, m) - _e2(x, a, kappa, m)) / np.where(near, 1.0, diff)
    s = x + b + m * kappa
    deriv = -(1 / s ** 2) * (1 / (x + kappa) + 1 / (b + kappa)) - (1 / s) / (b + kappa) ** 2
    return np.where(near, -deriv, quot)


def noise_correction(p, kappa, w, v, jump, lam_bar):
    """The covariance correction of arXiv:2608.02002 (eq. 38): the value is corrected by half the second functional
    derivative of the Riccati value map against the conditional covariance of the intensity forecast,
    Vbar = v0 + 1/2 sum_ij int int K_ij(u, v) Sigma_ij(u, v) du dv, so A and B gain the expectation of their
    second-order response (quadratic_response's X2, Y2 with z_t random) over the forecast's noise.
    Tiers are independent. For an exponential Hawkes tier (kernel decay beta, branching n, mean intensity lambar,
    each request raising the intensity by n beta, i.e. the ratio by jump = n beta / lambar) the deviation of the ratio
    from its forecast, z(u), has Cov(z(u), z(w)) = var(min(u, w)) exp(-kappa |u - w|) with
        var(u) = s_0 + s_1 exp(-kappa u) + s_2 exp(-2 kappa u),
        s_0 = jump^2 lambar / (2 kappa), s_1 = 2 s_0 eps, s_2 = -s_0 - s_1,
    eps the tier's current deviation: the covariance after a request (eq. 44's Sigma^{i,+}) follows from eps.
    Everything is evaluated at the stationary base (K constant), which is consistent at second order; each first-order
    quantity is a linear combination of the I_a above, whose equal-time second moments are _e2, so the expectations
    are closed form (no lag grid). Returns (na0, na1, nb0, nb1), (n_tiers, ...): the corrected coefficients are
    A + sum_t (na0_t + eps_t na1_t), B + sum_t (nb0_t + eps_t nb1_t). Checked against antithetic Monte Carlo of the
    full Riccati flow in tests/test_vr.py."""
    a_s, b_s = p["a_u"], p["b_u"]
    m_bar, k_mat, lam, vec, vinv = _spectrum(p)
    m_t, t_t = p["m_t"], p["t_t"]
    t_sum = t_t.sum(0)
    n_t, d = m_t.shape[0], a_s.shape[0]
    aa = lam[:, None] + lam[None, :]                                  # X1's rates in the eigenbasis, a_ij
    nh = vec.T @ m_bar @ vec                                          # P' Mbar P
    tau = np.einsum("ijl,jk,lm->kmi", t_sum, vec, vec)                # tau[k, m] = Tsum[P_k P_m']
    pi = np.einsum("aj,kla->jkl", vec, tau)                           # P_j' tau[k, l]
    tauh = np.einsum("ka,ab,lmb->klm", vinv, a_s, tau)                # (P^-1 A_s tau[l, m])_k
    na0, na1 = np.zeros((n_t, d, d)), np.zeros((n_t, d, d))
    nb0, nb1 = np.zeros((n_t, d)), np.zeros((n_t, d))
    for t in range(n_t):
        if jump[t] <= 0.0 or kappa[t] <= 0.0:
            continue
        k = kappa[t]
        gh = vinv @ (a_s @ m_t[t] @ a_s) @ vinv.T                     # X1 = -P [gh_ij I_aij] P'
        g0 = p["c1_t"][t] + _t(t_t[t], a_s) + m_t[t] @ b_s
        gv = vinv @ (a_s @ g0)
        phi, xi = [], []
        for m in range(3):
            e4 = _e2(aa[:, :, None, None], aa[None, None, :, :], k, m)
            qa = (vec @ np.einsum("ij,jk,kl,ijkl->il", gh, nh, gh, e4) @ vec.T          # E[X1 Mbar X1]
                  + w[t] @ m_t[t] @ a_s + a_s @ m_t[t] @ w[t])                         # E[z X1] = var W_t
            phi.append(_lyap(qa, lam, vec, vinv, m * k))
            psi = vec @ np.einsum("ij,kl,ijkl,jkl->i", gh, gh, e4, pi)                # E[X1 Tsum[X1]]
            # Y1 = P yh: yh_k = -gv_k I_lambda_k + sum_lm gh_lm tauh_klm (I_lambda_k - I_a_lm) / (a_lm - lambda_k)
            e_al = _e2(aa[:, :, None], lam[None, None, :], k, m)
            dd = _e2_divided(aa[:, :, None, None, None], lam[None, None, :, None, None], aa[None, None, None, :, :],
                             k, m)
            exy = -gh[:, :, None] * (-gv[None, None, :] * e_al + np.einsum("lm,klm,ijklm->ijk", gh, tauh, dd))
            omega = vec @ np.einsum("jk,ijk->i", nh, exy)                               # E[X1 Mbar Y1]
            bracket = (a_s @ (_t(t_sum, phi[m]) + _t(t_t[t], w[t]) + m_t[t] @ v[t]) + w[t] @ g0 + psi + omega)
            xi.append(-np.linalg.solve(k_mat + m * k * np.eye(d), bracket))
        c0 = jump[t] ** 2 * lam_bar[t] / (2 * k)
        na0[t], na1[t] = c0 * (phi[0] - phi[2]), 2 * c0 * (phi[1] - phi[2])
        nb0[t], nb1[t] = c0 * (xi[0] - xi[2]), 2 * c0 * (xi[1] - xi[2])
    return na0, na1, nb0, nb1


def grid(kappa, omega, ratio_max=10.0, tail=10.0, growth=1.1, first=1.0, courant=0.5):
    """Integration nodes u_0 = 0 < ... < U, U = tail / min kappa (the slowest tier back to its mean within e^-tail).
    Steps grow by `growth` from `first` seconds, finest where the forecast moves fastest, and never exceed
    courant / (omega ratio_max): the linearised Riccati flow relaxes at up to about 2 omega times the flow ratio, and
    RK4 needs |h rate| well inside its stability interval when a burst raises the flow ratio_max-fold."""
    k = np.asarray(kappa, float)
    u_max = tail / k[k > 0].min()
    h_max = courant / (omega * ratio_max)
    nodes, h = [0.0], first
    while nodes[-1] < u_max:
        nodes.append(nodes[-1] + min(h, h_max))
        h *= growth
    return np.array(nodes)


@njit(cache=True)
def _rhs(r, a, b, m_t, c1_t, t_t, n_inv, h, da, db):
    """da = A M A - H and db = A (c + M B) where tier t's flow is r_t times its mean."""
    d = a.shape[0]
    m = n_inv.copy()
    c = np.zeros(d)
    for t in range(r.size):
        for i in range(d):
            ci = c1_t[t, i]
            for j in range(d):
                m[i, j] += r[t] * m_t[t, i, j]
                for l in range(d):
                    ci += t_t[t, i, j, l] * a[j, l]
            c[i] += r[t] * ci
    ma = m @ a
    ama = a @ ma
    for i in range(d):
        for j in range(d):
            da[i, j] = ama[i, j] - h[i, j]
    g = c + m @ b
    for i in range(d):
        s = 0.0
        for j in range(d):
            s += a[i, j] * g[j]
        db[i] = s


@njit(cache=True)
def coeffs(ratio, kappa, nodes, m_t, c1_t, t_t, n_inv, h, a_u, b_u):
    """A(0), B(0) by classical RK4 backward over `nodes` from A(U) = a_u, B(U) = b_u, for the tiers' current intensity
    ratios lambda_t / lambar_t (`ratio`, 1 for a tier without memory)."""
    path = np.empty((ratio.size, nodes.size))
    mid = np.empty((ratio.size, nodes.size))
    for t in range(ratio.size):
        for i in range(nodes.size):
            path[t, i] = 1.0 + (ratio[t] - 1.0) * np.exp(-kappa[t] * nodes[i])
            if i > 0:
                mid[t, i] = 1.0 + (ratio[t] - 1.0) * np.exp(-kappa[t] * (nodes[i - 1] + nodes[i]) / 2)
    return _rk4(nodes, path, mid, m_t, c1_t, t_t, n_inv, h, a_u, b_u)


@njit(cache=True)
def coeffs_path(nodes, path, m_t, c1_t, t_t, n_inv, h, a_end, b_end):
    """A(0), B(0) for a deterministic forecast curve (the paper's value map V_0(t, q, m)): tier t's flow is path[t, i]
    times its mean at nodes[i], linear in between; classical RK4 backward over the nodes from A = a_end, B = b_end at
    the last node."""
    mid = np.empty_like(path)
    for i in range(1, nodes.size):
        mid[:, i] = (path[:, i - 1] + path[:, i]) / 2
    return _rk4(nodes, path, mid, m_t, c1_t, t_t, n_inv, h, a_end, b_end)


@njit(cache=True)
def _rk4(nodes, path, mid, m_t, c1_t, t_t, n_inv, h, a_end, b_end):
    """RK4 backward over the nodes, tier t's flow ratio path[t, i] at nodes[i] and mid[t, i] half way to nodes[i-1]."""
    d = a_end.shape[0]
    n_t = path.shape[0]
    a = a_end.copy()
    b = b_end.copy()
    k1a, k2a, k3a, k4a = np.empty((d, d)), np.empty((d, d)), np.empty((d, d)), np.empty((d, d))
    k1b, k2b, k3b, k4b = np.empty(d), np.empty(d), np.empty(d), np.empty(d)
    r0, rh, r1 = np.empty(n_t), np.empty(n_t), np.empty(n_t)
    for i in range(nodes.size - 1, 0, -1):
        hstep = nodes[i - 1] - nodes[i]                 # negative: from u_i back to u_{i-1}
        for t in range(n_t):
            r0[t] = path[t, i]
            r1[t] = path[t, i - 1]
            rh[t] = mid[t, i]
        _rhs(r0, a, b, m_t, c1_t, t_t, n_inv, h, k1a, k1b)
        _rhs(rh, a + hstep / 2 * k1a, b + hstep / 2 * k1b, m_t, c1_t, t_t, n_inv, h, k2a, k2b)
        _rhs(rh, a + hstep / 2 * k2a, b + hstep / 2 * k2b, m_t, c1_t, t_t, n_inv, h, k3a, k3b)
        _rhs(r1, a + hstep * k3a, b + hstep * k3b, m_t, c1_t, t_t, n_inv, h, k4a, k4b)
        a = a + hstep / 6 * (k1a + 2 * k2a + 2 * k3a + k4a)
        b = b + hstep / 6 * (k1b + 2 * k2b + 2 * k3b + k4b)
        a = (a + a.T) / 2
    return a, b
