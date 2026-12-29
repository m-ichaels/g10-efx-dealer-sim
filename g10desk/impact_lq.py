"""The desk's value with its own transient impact as state, for every currency at once: arXiv:2601.13421's HJB (eq. 11)
carried to d currencies in the quadratic approximation of g10desk/theory.py. Not registered and not run on any desk
day; the candidate for the integrated rule's hedging (F6 is per currency; C6's closed form needs 2A > k(1 - B0), which
fails at the desk's parameters).

State y = (q, x): positions q (USD m, each currency's USD value) and the transient displacements x (bp) that the desk's
own hedging leaves in each price, dx = (-rho x + Kt u) dt for a hedge at rate u (USD m per second), K = diag(kappa),
Kt = (1 - theta) K (a share theta stays in the price for good). The desk marks its positions at the displaced prices,
so it earns q'(-rho x + K u) per second, pays u'N u for the hedge, carries (gamma / 2) q'Sigma q and quotes request
class k at its shadow price D_k(y) = (V(y) - V(y + Eq v_k)) / z_k:
    0 = -(gamma/2) q'Sigma q - rho q'x - rho x'grad_x V + sup_u [(grad_q V + Kt grad_x V + K q)'u - u'N u]
        + sum_k lam_k z_k H_k(D_k(y) + mu_k) - const.
With H_k replaced by its second-order expansion at mu_k (theory.hamiltonian), V(y) = -y'Py - b'y - c solves it exactly:
    P R P + P F + F'P = Q,  (P R + F') b = -P Eq (c1 + T[Pqq]),
    G = [I; Kt],  R = G N^-1 G' + Eq Mc Eq',  F = rho Ex Ex' - (1/2) G N^-1 K Eq',
    Q = (gamma/2) Eq Sigma Eq' + (rho/2)(Eq Ex' + Ex Eq') - (1/4) Eq K N^-1 K Eq',
with Mc = sum_k 2 a2_k lam_k v_k v_k' / z_k and c1 + T = sum_k 2 lam_k (a1_k + a2_k v_k'Pqq v_k / z_k) v_k (theory's
M - N^-1 and -M B). The mean state follows dy/dt = -(F + R P) y. Q is indefinite (the marks gain from the desk's own
impact), so the solution taken is the stabilising one (scipy's Schur method), the one whose closed loop is stable; with
K = 0 its q block is theory.riccati's (A, B).

Controls in the simulator's discrete time (hedges every dt_h seconds): a request is quoted at its shadow price, which
gains 2 v_k'Pqx x / z_k from the displacement; a hedge v trades through a block book (cost kappa v^2 / 2), moves the
marks of q + v by K v and leaves Kt v in x, so it maximises
    V(y + G v) - V(y) + (q + v)'K v - v'K v / 2 - v'(N_eta / dt_h) v - psi'|v| = c'v - v'H v - psi'|v|,
    c = -2 G'P y - G'b + K q (the execution signal of the HJB),  H = G'P G + N_eta / dt_h - K / 2,
by coordinate descent (H is positive definite at the desk's parameters). Hedging at rate u in chunks of u dt_h then
costs (eta - kappa dt_h / 2) u^2 per second net of the chunk's own mark, the N this module's value uses.
"""
import numpy as np
import scipy.linalg as sla

from g10desk import theory


def _blocks(d):
    eq = np.vstack([np.eye(d), np.zeros((d, d))])
    ex = np.vstack([np.zeros((d, d)), np.eye(d)])
    return eq, ex


def system(classes, sigma, n_cost, gamma, kappa, rho, theta=0.0):
    """(R, F, Q, G, Mc, a1, a2) of the Riccati system above."""
    d = sigma.shape[0]
    lam, z, v = classes["lam"], classes["z"], classes["v"]
    _, a1, a2 = theory.hamiltonian(classes["mu"], classes["alpha"], classes["beta"])
    mc = np.einsum("k,ki,kj->ij", 2 * a2 * lam / z, v, v)
    eq, ex = _blocks(d)
    k = np.diag(np.asarray(kappa, dtype=float))
    ninv = np.diag(1 / np.asarray(n_cost, dtype=float))
    g = eq + ex @ ((1 - theta) * k)
    r = g @ ninv @ g.T + eq @ mc @ eq.T
    f = rho * ex @ ex.T - 0.5 * g @ ninv @ k @ eq.T
    q = gamma / 2 * eq @ sigma @ eq.T + rho / 2 * (eq @ ex.T + ex @ eq.T) - 0.25 * eq @ k @ ninv @ k @ eq.T
    return (r + r.T) / 2, f, (q + q.T) / 2, g, mc, a1, a2


def riccati(classes, sigma, n_cost, gamma, kappa, rho, theta=0.0):
    """dict(p (2d, 2d), b (2d,), residual (relative), rates (eigenvalues of the closed loop -(F + R P))). Raises when the
    stabilising solution does not exist or its closed loop is not stable."""
    d = sigma.shape[0]
    r, f, q, _, mc, a1, a2 = system(classes, sigma, n_cost, gamma, kappa, rho, theta)
    w, u = np.linalg.eigh(r)
    root = u * np.sqrt(np.clip(w, 0, None))                         # root root' = R
    p = sla.solve_continuous_are(-f, root, q, np.eye(2 * d))
    p = (p + p.T) / 2
    rates = np.linalg.eigvals(-(f + r @ p))
    if not np.all(rates.real < 0):
        raise ValueError(f"no stabilising solution: closed-loop eigenvalue {rates.real.max():.3g}")
    resid = np.abs(p @ r @ p + p @ f + f.T @ p - q).max() / np.abs(q).max()
    lam, z, v = classes["lam"], classes["z"], classes["v"]
    vav = np.einsum("ki,ij,kj->k", v, p[:d, :d], v)
    c1t = np.einsum("k,ki->i", 2 * lam * (a1 + a2 * vav / z), v)
    eq, _ = _blocks(d)
    b = -np.linalg.solve(p @ r + f.T, p @ eq @ c1t)
    return dict(p=p, b=b, residual=float(resid), rates=rates)


def controls(p, b, kappa, eta, dt_h, theta=0.0):
    """The simulator's coefficients: a = Pqq and b = b_q as theory's (A, B) in the quotes, qx = 2 Pqx (the quotes'
    displacement term), and the hedge's c = cq q + cx x + c0 and H."""
    d = p.shape[0] // 2
    k = np.diag(np.asarray(kappa, dtype=float))
    kt = (1 - theta) * k
    eq, ex = _blocks(d)
    g = eq + ex @ kt
    h = g.T @ p @ g + np.diag(np.asarray(eta, dtype=float) / dt_h) - k / 2
    return dict(a=p[:d, :d].copy(), b=b[:d].copy(), qx=2 * p[:d, d:], cq=-2 * g.T @ p @ eq + k,
                cx=-2 * g.T @ p @ ex, c0=-g.T @ b, h=(h + h.T) / 2)


def shadow(ctl, q, x, v, z):
    """D_k = (V(y) - V(y + Eq v)) / z for one request (v its currency vector)."""
    return (2 * v @ (ctl["a"] @ q) + v @ ctl["a"] @ v + v @ ctl["b"] + v @ (ctl["qx"] @ x)) / z


def hedge(ctl, q, x, psi, sweeps=50, tol=1e-10):
    """argmax_v c'v - v'H v - psi'|v| by coordinate descent (the simulator's rule)."""
    c = ctl["cq"] @ q + ctl["cx"] @ x + ctl["c0"]
    h = ctl["h"]
    v = np.zeros(q.size)
    for _ in range(sweeps):
        change = 0.0
        for i in range(q.size):
            r = c[i] - 2 * (h[i] @ v - h[i, i] * v[i])
            new = np.sign(r) * max(abs(r) - psi[i], 0.0) / (2 * h[i, i])
            change = max(change, abs(new - v[i]))
            v[i] = new
        if change < tol:
            break
    return v


def hjb_rhs(y, classes, sigma, n_cost, gamma, kappa, rho, p, b, theta=0.0):
    """The expanded HJB's right-hand side at y for V = -y'Py - b'y (exact sup over u): constant in y when (P, b)
    solve the system."""
    d = sigma.shape[0]
    q, x = y[:d], y[d:]
    k = np.asarray(kappa, dtype=float)
    grad = -2 * p @ y - b
    gq, gx = grad[:d], grad[d:]
    p_e = gq + (1 - theta) * k * gx + k * q
    lam, z, v, mu = classes["lam"], classes["z"], classes["v"], classes["mu"]
    h0, a1, a2 = theory.hamiltonian(mu, classes["alpha"], classes["beta"])
    dk = (2 * v @ (p[:d] @ y) + np.einsum("ki,ij,kj->k", v, p[:d, :d], v) + v @ b[:d]) / z
    quotes = np.sum(lam * z * (h0 + a1 * dk + 0.5 * a2 * dk ** 2))
    return (-0.5 * gamma * q @ sigma @ q - rho * q @ x - rho * x @ gx + np.sum(p_e ** 2 / (4 * np.asarray(n_cost)))
            + quotes)
