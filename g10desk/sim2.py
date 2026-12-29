"""The event loop extended for M1 and M6 (numba): Obizhaeva-Wang impact of the desk's own hedging, the fair last-look
protocol with a tolerance, and reputation feedback that thins each tier's flow. `run` in sim.py stays as the reference
the C++ port matches; with kappa = 0, ll_mode = 1 and rep_g = 0 this loop returns exactly what `run` returns.

Impact (per currency i, in bp of its USD value): a hedge of v (USD m, > 0 buys the currency) walks a block-shaped book
of depth 1 / kappa_i (USD m per bp), paying psi_i |v| + kappa_i v^2 / 2 on top of the temporary cost eta_i v^2 / dt,
and displaces the price by kappa_i v, of which a share theta stays (permanent) and the rest decays at rate rho_t (1/s).
The displacement moves every price the desk and its clients see and the marks of the desk's positions.

Last look (ll_mode): 1 rejects when the mid has moved more than `tol` bp either way since the reference price; 2, the
fair protocol of arXiv:2603.07752, rejects when it has moved more than `tol` against the desk and passes a favourable
move beyond `tol` to the client. Reputation: each tier's rejection score R (an EMA over its requests that reach a deal
decision, R <- (1 - rep_rho) R + rep_rho (1 - accepted)) scales its flow by g(R) = exp(-rep_g R); a request is present
only when its pre-drawn uniform u_rep is below g(R), so every policy still meets the same draws.
"""
import numpy as np
from numba import njit

from g10desk.hsn import C as RL_C, L as RL_L, LOG_SKEW_MAX, LOG_STD_IDX, N_SCALAR as RL_NS, OFFSET_MAX, RISK_SCALE
from g10desk.hsn import nb_mean
from g10desk.lastlook_hjb import _interp_r, best_quote
from g10desk.sim import _w_exp


@njit(cache=True)
def _eff(value, g, i, disp):
    return value[g, i] * (1.0 + disp[i] * 1e-4)


@njit(cache=True)
def _mid2(value, g, bi, qi, disp):
    vb = _eff(value, g, bi, disp) if bi >= 0 else 1.0
    vq = _eff(value, g, qi, disp) if qi >= 0 else 1.0
    return vb / vq


@njit(cache=True)
def _hedge2(q, i, v, psi_gi, eta_i, kappa_i, theta_p, dt_h, acc, tra, per, inv_acc):
    """Trade v of currency i against USD: costs, then the price displacement and the revaluation of the position."""
    q[i] += v
    acc[0] += psi_gi * abs(v)
    acc[1] += eta_i * v * v / dt_h
    acc[2] += abs(v)
    if kappa_i != 0.0:
        acc[3] += 0.5 * kappa_i * v * v
        old = tra[i] + per[i]
        tra[i] += (1.0 - theta_p) * kappa_i * v
        per[i] += theta_p * kappa_i * v
        ratio = (1.0 + (tra[i] + per[i]) * 1e-4) / (1.0 + old * 1e-4)
        inv_acc[0] += q[i] * (ratio - 1.0) * 1e4
        q[i] *= ratio


@njit(cache=True)
def _client_mu(c, pr, cs, cw, k_prior, w0, pair_vol, as_sqrt):
    """Expected adverse move (bp) of a fill from client c in pair pr: the posterior mean of the client's normalised
    markout (prior k_prior[c] with weight w0 in USD m, then its own fills), times the pair's volatility over the horizon."""
    k = (w0 * k_prior[c] + cs[c]) / (w0 + cw[c])
    return max(k, 0.0) * pair_vol[pr] * as_sqrt


@njit(cache=True)
def _signal(sig, bi, qi, s, w):
    """M9b: a client's fill of side s (+1 buys the base) whose expected move in the client's favour is w bp moves the
    signal of each of the pair's currencies by +-w, split equally between the two currencies of a cross."""
    e = 1.0 if bi < 0 or qi < 0 else 0.5
    if bi >= 0:
        sig[bi] += s * w * e
    if qi >= 0:
        sig[qi] -= s * w * e


@njit(cache=True)
def _tab(tab, i, q, x, q0, dq, x0, dx, nx, extrap):
    """tab[i] at (q, x), bilinear on the grid q0 + j dq (j < tab.shape[1]) by x0 + l dx (l < nx); x is held to its
    grid, and beyond the q grid the edge cell's slope continues (extrap) or the edge value holds."""
    nq = tab.shape[1]
    fq = (q - q0) / dq
    fqc = min(max(fq, 0.0), nq - 1.0)
    j = min(int(fqc), nq - 2)
    wq = fqc - j
    if nx == 1:
        lo = tab[i, j, 0]
        hi = tab[i, j + 1, 0]
    else:
        fx = min(max((x - x0) / dx, 0.0), nx - 1.0)
        l = min(int(fx), nx - 2)
        wx = fx - l
        lo = tab[i, j, l] * (1.0 - wx) + tab[i, j, l + 1] * wx
        hi = tab[i, j + 1, l] * (1.0 - wx) + tab[i, j + 1, l + 1] * wx
    val = lo * (1.0 - wq) + hi * wq
    if extrap and fq != fqc:
        val += (hi - lo) * (fq - fqc)
    return val


@njit(cache=True)
def _filter_fill(sig, gain, w, bi, qi, base_change, quote_change):
    """F9, F7: a fill's changes of the desk's legs, weighted by its tier's w, into its currencies' filtered signals."""
    if bi >= 0:
        sig[bi] += gain[bi] * w * base_change
    if qi >= 0:
        sig[qi] += gain[qi] * w * quote_change


@njit(cache=True)
def _quad(q, sigma):
    """q' sigma q."""
    d = q.size
    s = 0.0
    for i in range(d):
        for j in range(d):
            s += q[i] * sigma[i, j] * q[j]
    return s


@njit(cache=True)
def _rl_act(g, n_rows, step_s, s, zz, t_k, p, mu_k, pscale, q, sigma, par, std, eps, times, gaps, sc, out):
    """F11: the state and action of one request (g10desk/hsn.py). Fills gaps (C, L) with the seconds since each
    channel's last L requests (inf where absent; `times` holds their arrival times, -inf where absent), sc with the
    scalar state, and out with the network's mean action plus std times the draws eps (2,)."""
    t_now = g * step_s
    for c in range(RL_C):
        for l in range(RL_L):
            gaps[c, l] = t_now - times[c, l]
    for i in range(RL_NS):
        sc[i] = 0.0
    sc[0] = s
    sc[1] = np.log(zz)
    sc[2] = p / pscale
    sc[3] = mu_k / pscale
    sc[4] = np.sqrt(max(_quad(q, sigma), 0.0) * 3600.0) / RISK_SCALE
    sc[5] = g / n_rows
    if 6 + t_k < RL_NS:
        sc[6 + t_k] = 1.0
    nb_mean(par, gaps, sc, out)
    out[0] += std * eps[0]
    out[1] += std * eps[1]


@njit(cache=True)
def _vr_set(a, b, exc, hk_mu0, hk_branch, hk_decay, lam_bar, a0, b0, vr_w, vr_v, vr_w2, vr_v2, eps):
    """The Volterra-Riccati coefficients from the tracked memory: each tier's intensity ratio deviation
    eps_t = lambda_t / lambar_t - 1, A = a0 + sum_t eps_t vr_w[t] + sum_ts eps_t eps_s vr_w2[t, s], likewise B."""
    n_t, d = vr_v.shape
    for i in range(d):
        b[i] = b0[i]
        for j in range(d):
            a[i, j] = a0[i, j]
    for t in range(n_t):
        eps[t] = 0.0
        if lam_bar[t] > 0.0:
            eps[t] = (hk_mu0[t] + hk_branch[t] * hk_decay[t] * exc[t]) / lam_bar[t] - 1.0
            for i in range(d):
                b[i] += eps[t] * vr_v[t, i]
                for j in range(d):
                    a[i, j] += eps[t] * vr_w[t, i, j]
    for t in range(n_t):
        for s in range(n_t):
            e2 = eps[t] * eps[s]
            if e2 != 0.0:
                for i in range(d):
                    b[i] += e2 * vr_v2[t, s, i]
                    for j in range(d):
                        a[i, j] += e2 * vr_w2[t, s, i, j]


def neutral_tail(n, n_tiers, d=9):
    """run2's arguments from sig_on to the end with every feature off, for n requests and n_tiers tiers (for callers
    outside desk.simulate)."""
    from g10desk import hsn
    return (False, 60.0, np.zeros((d, d)), np.ones(n), np.zeros(n_tiers), 1.0, np.zeros(n_tiers, np.bool_),
            0, np.zeros((n_tiers, d, d)), np.zeros((n_tiers, d)), np.zeros((n_tiers, n_tiers, d, d)),
            np.zeros((n_tiers, n_tiers, d)), 0, np.zeros((1, d, d)), np.zeros((1, d)),
            False, np.zeros((d, 2, 1)), np.zeros((d, 2, 1)), 0.0, 1.0, np.zeros(d), np.ones(d), np.ones(d, np.int64),
            False, np.zeros((n_tiers, 2)), np.zeros(n), np.ones(n),
            False, np.zeros((1, d)), np.zeros((1, d)), np.zeros((1, d)), np.zeros(d), np.zeros(d), np.zeros(d),
            np.zeros(n_tiers),
            False, np.zeros(hsn.n_params()), np.zeros((1, 2)), np.zeros((d, d)), np.zeros(1), False,
            np.zeros((1, hsn.C, hsn.L)), np.zeros((1, hsn.N_SCALAR)), np.zeros((1, 2)), np.zeros((1, 2)),
            np.zeros(1, np.bool_), np.zeros(2), False, np.zeros(1),
            False, np.zeros((d, d)), np.zeros((d, d)), np.zeros((d, d)), np.zeros((d, d)), np.zeros(d),
            False, 1.0, np.ones(d), 1.0, 0.0, 1.0, np.ones(1), np.zeros(d), np.zeros(d))


@njit(cache=True)
def run2(value, psi, row, pair, side, z, u, u_rep, tier, alpha_d, beta_d, alpha_t, beta_t, mu, ll, tol, pair_base,
         pair_quote, a, b, eta, skew, mode, limit, hedge_every, lat, hold, step_s, snap_every,
         kappa, rho_t, theta_p, ll_mode, rep_rho, rep_g, n_tiers, sched, b0, keff,
         client, k_prior, w0, pair_vol, as_rows, as_sqrt, learn, ext_gate,
         hk_on, hk_decay, hk_branch, hk_mu0, hk_weight, a_grid, b_grid, x_grid,
         wr_alpha, wr_gmin, wr_ups, wr_r0, wr_init, hr_kappa, hr_target, sig_on, sig_h, sig_k,
         u_flip, rd_rho, rd_sref, flat, vr_on, vr_w, vr_v, vr_w2, vr_v2, ab_rows, ab_a, ab_b,
         nv_on, nv_v, nv_u, nv_q0, nv_dq, nv_x0, nv_dx, nv_nx, ll_opt, ll_w, ll_m, ll_nu,
         br_on, br_cs, br_cq, br_c0, br_gain, br_decay, br_drift, br_w,
         rl_on, rl_par, rl_eps, rl_sigma, rl_pscale, rl_log, rl_gaps, rl_sc, rl_act, rl_cum, rl_dec, rl_end,
         ref_on, ref_shift, lq_on, lq_qx, lq_h, lq_cq, lq_cx, lq_c0,
         ro_on, ro_keep, ro_var, ro_vcap, ro_dd, ro_dmult, ro_ev, ro_cap, ro_ba):
    """Arguments as sim.run, then: kappa (d,), rho_t, theta_p (impact); ll_mode; rep_rho, rep_g, n_tiers (reputation;
    `tier` and `u_rep` per request); sched (n_hedges, d), the amounts mode 3 trades at each hedge time (a scheduled
    execution such as a TWAP); b0 and keff (d,), the transient-impact terms of arXiv:2601.13421's stationary policy:
    the hedge signal becomes p_E = -(2 A q + B) + keff q - b0 x and every quote's inventory cost gains
    sum_i v_i b0_i x_i / z, with x the transient displacement (zeros give the impact-blind policy); client (n,),
    k_prior (clients,), w0, pair_vol (16,), as_rows, as_sqrt, learn, ext_gate: with learn the desk prices each request
    with its client's posterior adverse move (_client_mu), updated as each fill's markout matures as_rows later; with
    ext_gate a fill whose client's expected adverse move exceeds the half-spread of its legs is hedged at once;
    hk_on with hk_decay, hk_branch, hk_mu0, hk_weight (n_tiers,) and a_grid (G, d, d), b_grid (G, d), x_grid (G,): the
    desk tracks each tier's Hawkes intensity from the requests it sees, forms the flow multiplier
    x = sum_t hk_weight_t (lambda_t / lambda_bar_t - 1) and quotes and hedges with A(x), B(x) interpolated on the grid
    (memory-aware quadratic approximation, M8); wr_alpha, wr_gmin, wr_ups, wr_r0, wr_init (n_tiers,): for tiers with
    wr_alpha > 0 the desk's win-ratio score R (an EMA over the tier's requests of whether the quote was hit) gates
    the tier's flow by G(R) = gmin + (1 - gmin) / (1 + exp(-ups (R - r0))) (arXiv:2607.11328); hr_kappa, hr_target
    (n_tiers,): hit-ratio targeting, the inventory cost of a tier's quote lowered by hr_kappa (hr_target - R)
    (arXiv:2604.20406's dual shift, fed by the observed score); sig_on with sig_h (s) and sig_k (d, d): the desk reads
    its own fills as a signal (M9b), each fill adding its request's expected adverse move mu (bp) to its currencies'
    signal (_signal), which decays with time constant sig_h, and quotes and hedges with B - sig_k sig / sig_h, the
    drift sig / sig_h (bp a second) entering the linear term (sig_k = (A M)^-1); u_flip (n,), rd_rho (n_tiers,),
    rd_sref, flat (n_tiers,): skew readers (M9, the reader model of fx-skew-internalisation's fxmm engine): a request of a tier with
    rd_rho > 0 on the side that would reduce the desk's risk is moved to the other side when u_flip < rd_rho |s| /
    rd_sref, s = 2 (A q) the inventory skew the tier is shown (bp), so readers trade against the position the skew
    reveals; the desk shows a tier with `flat` a ladder without the inventory term (2508.20225's "No Skew"), which leaves
    a reader nothing to read; vr_on (0 off, 1 or 2) with vr_w (n_tiers, d, d), vr_v (n_tiers, d), vr_w2 (n_tiers,
    n_tiers, d, d) and vr_v2 (n_tiers, n_tiers, d), with hk_on: the Volterra-Riccati rule (g10desk/vr.py),
    A = a_grid[0] + sum_t eps_t vr_w[t] + sum_ts eps_t eps_s vr_w2[t, s], likewise B, from each tier's intensity ratio
    eps_t = lambda_t / lambda_bar_t - 1, in place of the grid: at the start of every row from the memory so far
    (vr_on 1, the pre-request forecast of arXiv:2608.02002, eq. 32), and with vr_on 2 also after each request has
    raised its tier's memory, before that request is quoted (state feedback, eqs. 42 and 44); ab_rows > 0 with ab_a
    (n_slots, d, d) and ab_b (n_slots, d): A and B through the day (F1, the seasonal forecast's time-dependent Riccati
    solution), slot j at row j ab_rows, linear in between; nv_on with nv_v and nv_u (d, nq, nx) and the grids nv_q0,
    nv_dq (inventory, USD m) and nv_x0, nv_dx (d,), nv_nx (d,) (impact state, bp): per-currency value and speed tables
    (F6, g10desk/impact_hjb.py) in place of A and B: a request's shadow price is the sum over its legs of
    (V(q, x) - V(q + v, x)) / z at the transient displacement x, and each hedge trades the tabulated speed times the
    hedge interval; ll_opt with ll_w (n_tiers, n_r) (each tier's reputation value on [0, 1]) and ll_m, ll_nu (n,) (each
    request's latency-mark mean and s.d., bp): a request under the fair protocol (ll_mode 2) is quoted, and given its
    tolerance, by arXiv:2603.07752's joint optimum (g10desk/lastlook_hjb.py) at its shadow price plus the reputation
    term (W(R) - W(R_acc)) / z and with J = W(R_rej) - W(R), R its tier's score; br_on with br_cs, br_cq, br_c0
    (n_hedges, d), br_gain, br_decay, br_drift (d,) and br_w (n_tiers,): filtered-flow hedging (F9, F7) in place of
    mode 0's rule: each currency's signal S follows dS = -br_decay S dt + br_gain (dY + br_drift dt), dY the changes of
    the desk's legs from client fills times their tier's br_w, and hedge j trades (br_cs S + br_cq q + br_c0) times the
    hedge interval, row j of the tables (their last row beyond them); rl_on with rl_par (g10desk/hsn.py's flat
    parameters), rl_eps (n, 2) standard normal draws (zeros: the mean action), rl_sigma (d, d) and rl_pscale (n,), each
    pair's spread scale: the Hawkes-Structured Network sets each request's two residuals (F11), its shadow price times
    exp(a_1) plus a_0 times the spread scale (bp), each action clipped to its range; with rl_log each decision's state
    (rl_gaps (n, C, L), rl_sc (n, N_SCALAR)), unclipped action (rl_act (n, 2)) and the P&L and integral of q' rl_sigma
    q dt so far (rl_cum (n, 2)) are written, rl_dec marking the requests decided; rl_end (2,) gets the final P&L and
    integral; ref_on with ref_shift (n,) (bp): each request is quoted around its reference mid moved by ref_shift (the
    micro-price), while last look still measures the move from the unmoved mid; lq_on with lq_qx, lq_h, lq_cq, lq_cx
    (d, d) and lq_c0 (d,): the multi-currency impact-aware rule (g10desk/impact_lq.py), every quote's inventory cost
    gaining its legs' displacement term, sum_i v_i (lq_qx tra)_i / z, beside the b0 terms, and in mode 0 (unless the
    filtered-flow hedging or the tables hedge) each hedge v maximising c'v - v'H v - psi'|v| with c = lq_cq q + lq_cx tra
    + lq_c0 and H = lq_h, by mode 0's coordinate descent (the same sweeps and stopping rule); ro_on with ro_keep,
    ro_var (d,), ro_vcap, ro_dd, ro_dmult, ro_ev (n_rows,), ro_cap and ro_ba (d,): the risk layer (g10desk/overlay.py)
    on a static rule (refused with the memory, the schedule, the own-flow signal, the Volterra-Riccati rule, the tables,
    the filtered-flow hedging or the impact-aware rule): at the start of each row A = s A0 and B = B0 + (s - 1) ro_ba,
    s = s_vol s_dd ro_ev[g], where s_vol is the square root of the mean over currencies of an EWMA (weight ro_keep a
    row) of squared one-row returns (bp^2) over ro_var, held to [1, ro_vcap], and s_dd is ro_dmult once the day's P&L
    has fallen more than ro_dd (> 0) below its running peak, for the rest of the run; in mode 0 a hedge that would
    leave a currency beyond ro_cap (> 0) is cut back to it. Returns sim.run's twelve items, then the final displacement
    (d,) and the book-walking cost."""
    if ro_on and (hk_on or ab_rows > 0 or sig_on or vr_on != 0 or nv_on or br_on or lq_on):
        raise ValueError("ro_on applies to a static rule only")
    n_rows, d = value.shape
    n = row.size
    q = np.zeros(d)
    status = np.zeros(n, np.int8)          # 0 not hit, 1 filled, 2 rejected at last look, 3 absent (reputation)
    delta = np.zeros(n)
    price = np.zeros(n)
    ref = np.zeros(n)
    exec_row = np.full(n, -1, np.int64)
    pnl = np.zeros(n)
    pend = np.empty(n, np.int64)
    head, tail = 0, 0
    acc = np.zeros(4)                      # hedge half-spread, temporary (eta) cost, hedge volume, book-walking cost
    inv_acc = np.zeros(1)
    spread = 0.0
    tra = np.zeros(d)                      # transient displacement, bp
    per = np.zeros(d)                      # permanent displacement, bp
    hist = np.zeros((lat + 1, d))          # displacement at the end of recent rows (for the latency-delayed reference)
    rep = np.zeros(n_tiers)
    n_snap = (n_rows - 1) // snap_every + 1
    snap_q = np.zeros((n_snap, d))
    snap_pnl = np.zeros((n_snap, 4))
    dt_h = hedge_every * step_s
    decay = np.exp(-rho_t * step_s)
    vh = np.zeros(d)
    disp = np.zeros(d)
    disp_ref = np.zeros(d)
    nc = k_prior.size
    cs = np.zeros(nc)                      # per client: sum of z x normalised markout, and sum of z
    cw = np.zeros(nc)
    mq = np.empty(n, np.int64)             # fills waiting for their markout
    mq_m = np.zeros(n)
    mh, mt = 0, 0
    exc = np.zeros(n_tiers)                # Hawkes excitation per tier (sum of decayed request marks)
    wr = wr_init.copy()                    # win-ratio score per tier
    hk_fade = np.exp(-hk_decay * step_s)
    lam_bar = hk_mu0 / np.maximum(1.0 - hk_branch, 1e-12)
    if hk_on:
        a = a_grid[0].copy()
        b = b_grid[0].copy()
    elif sig_on:
        b = b.copy()                       # moved below; the caller's array stays as passed
    if ab_rows > 0:
        a = ab_a[0].copy()
        b = ab_b[0].copy()
    if ro_on:
        a = a.copy()                       # scaled in place each row; the caller's arrays stay as passed
        b = b.copy()
    b_sig = b.copy()
    ro_a0 = a.copy()                       # the risk layer: the unscaled rule, the volatility EWMA and the drawdown state
    ro_b0 = b.copy()
    ro_v = ro_var.copy()
    ro_svol = 1.0
    ro_peak = 0.0
    ro_trip = False
    ro_last = 1.0
    vr_eps = np.zeros(n_tiers)
    sig_adj = np.zeros(d)
    nv_amt = np.zeros(d)
    lq_c = np.zeros(d)
    tol_use = tol.copy() if ll_opt else tol
    n_slots = ab_a.shape[0]
    sig = np.zeros(d)                      # M9b: expected moves still to come from the desk's own fills, bp
    sig_fade = np.exp(-step_s / sig_h) if sig_on else 1.0
    if rd_rho.size > 0 and rd_rho.max() > 0.0:
        side = side.copy()                 # readers move requests; the caller's stream stays as passed
    br_s = np.zeros(d)                     # F9, F7: each currency's filtered signal
    br_fade = np.exp(-br_decay * step_s)
    br_add = np.zeros(d)                   # the drift's part of the filter over one row
    if br_on:
        for i in range(d):
            br_add[i] = br_gain[i] * br_drift[i] * (step_s if br_decay[i] == 0.0 else (1.0 - br_fade[i]) / br_decay[i])
    n_br = br_cs.shape[0]
    rl_times = np.full((RL_C, RL_L), -np.inf)   # F11: arrival times of each channel's last L requests, s
    rl_head = np.zeros(RL_C, np.int64)
    rl_x = np.empty((RL_C, RL_L))
    rl_s = np.zeros(RL_NS)
    rl_a = np.zeros(2)
    rl_std = np.exp(rl_par[LOG_STD_IDX]) if rl_on else 0.0
    rl_risk = 0.0                          # F11: the integral of q' rl_sigma q dt so far
    ev = 0
    for g in range(n_rows):
        if ab_rows > 0:
            js = g // ab_rows
            fs = (g - js * ab_rows) / ab_rows
            js1 = js + 1 if js + 1 < n_slots else js
            if js >= n_slots:
                js, js1, fs = n_slots - 1, n_slots - 1, 0.0
            for i in range(d):
                b[i] = ab_b[js, i] + fs * (ab_b[js1, i] - ab_b[js, i])
                for j in range(d):
                    a[i, j] = ab_a[js, i, j] + fs * (ab_a[js1, i, j] - ab_a[js, i, j])
        if hk_on and vr_on:
            for t in range(n_tiers):
                exc[t] *= hk_fade[t]
            _vr_set(a, b, exc, hk_mu0, hk_branch, hk_decay, lam_bar, a_grid[0], b_grid[0], vr_w, vr_v, vr_w2, vr_v2,
                    vr_eps)
        elif hk_on:
            xm = 0.0
            for t in range(n_tiers):
                exc[t] *= hk_fade[t]
                if hk_weight[t] != 0.0 and lam_bar[t] > 0.0:
                    lam_t = hk_mu0[t] + hk_branch[t] * hk_decay[t] * exc[t]
                    xm += hk_weight[t] * (lam_t / lam_bar[t] - 1.0)
            ng = x_grid.size
            if xm <= x_grid[0]:
                jg, fr = 0, 0.0
            elif xm >= x_grid[ng - 1]:
                jg, fr = ng - 2, 1.0
            else:
                jg = 0
                while x_grid[jg + 1] < xm:
                    jg += 1
                fr = (xm - x_grid[jg]) / (x_grid[jg + 1] - x_grid[jg])
            for i in range(d):
                b[i] = b_grid[jg, i] + fr * (b_grid[jg + 1, i] - b_grid[jg, i])
                for j in range(d):
                    a[i, j] = a_grid[jg, i, j] + fr * (a_grid[jg + 1, i, j] - a_grid[jg, i, j])
        if sig_on:
            for i in range(d):
                sig[i] *= sig_fade
            for i in range(d):
                adj = 0.0
                for j in range(d):
                    adj += sig_k[i, j] * sig[j]
                sig_adj[i] = adj
                b[i] = (b[i] if hk_on or ab_rows > 0 else b_sig[i]) - adj / sig_h
        if g > 0:
            for i in range(d):
                old = tra[i] + per[i]
                tra[i] *= decay
                ratio = value[g, i] / value[g - 1, i] * (1.0 + (tra[i] + per[i]) * 1e-4) / (1.0 + old * 1e-4)
                inv_acc[0] += q[i] * (ratio - 1.0) * 1e4
                q[i] *= ratio
        if br_on and g > 0:
            for i in range(d):
                br_s[i] = br_s[i] * br_fade[i] + br_add[i]
        for i in range(d):
            disp[i] = tra[i] + per[i]
        if ro_on:
            if g > 0:
                tot = 0.0
                for i in range(d):
                    r_i = (value[g, i] / value[g - 1, i] - 1.0) * 1e4
                    ro_v[i] = ro_keep * ro_v[i] + (1.0 - ro_keep) * r_i * r_i
                    tot += ro_v[i] / ro_var[i]
                ro_svol = min(max(np.sqrt(tot / d), 1.0), ro_vcap)
            cum = spread + inv_acc[0] - acc[0] - (acc[1] + acc[3])
            if cum > ro_peak:
                ro_peak = cum
            if ro_dd > 0.0 and ro_peak - cum > ro_dd:
                ro_trip = True
            s_ro = ro_svol * (ro_dmult if ro_trip else 1.0) * ro_ev[g]
            if s_ro != ro_last:
                for i in range(d):
                    b[i] = ro_b0[i] + (s_ro - 1.0) * ro_ba[i]
                    for j in range(d):
                        a[i, j] = s_ro * ro_a0[i, j]
                ro_last = s_ro
        while mh < mt and exec_row[mq[mh]] + as_rows <= g:
            k = mq[mh]
            m_now = _mid2(value, g, pair_base[pair[k]], pair_quote[pair[k]], disp)
            xn = side[k] * (m_now / mq_m[mh] - 1.0) * 1e4 / (pair_vol[pair[k]] * as_sqrt)
            cs[client[k]] += z[k] * xn
            cw[client[k]] += z[k]
            mh += 1
        while head < tail and exec_row[pend[head]] <= g:
            k = pend[head]
            head += 1
            bi, qi = pair_base[pair[k]], pair_quote[pair[k]]
            m = _mid2(value, g, bi, qi, disp)
            s = side[k]
            y = -s * (m / ref[k] - 1.0) * 1e4                    # the move in the desk's favour, bp
            accepted = True
            if ll_mode == 1:
                accepted = abs(y) <= tol_use[k]
            elif ll_mode == 2:
                if y < -tol_use[k]:
                    accepted = False
                elif y > tol_use[k]:
                    price[k] = price[k] * (1.0 - s * (y - tol_use[k]) * 1e-4)   # pass the move beyond tol to the client
            if rep_g != 0.0:
                rep[tier[k]] = (1.0 - rep_rho) * rep[tier[k]] + rep_rho * (0.0 if accepted else 1.0)
            if not accepted:
                status[k] = 2
                pnl[k] = s * (price[k] / m - 1.0) * 1e4 * z[k]
            else:
                status[k] = 1
                if bi >= 0:
                    q[bi] -= s * z[k]
                if qi >= 0:
                    q[qi] += s * z[k] * price[k] / m
                pnl[k] = s * (price[k] / m - 1.0) * 1e4 * z[k]
                spread += pnl[k]
                if br_on:
                    _filter_fill(br_s, br_gain, br_w[tier[k]], bi, qi, -s * z[k], s * z[k] * price[k] / m)
                if sig_on:
                    _signal(sig, bi, qi, s, mu[k])
                if learn:
                    mq[mt] = k
                    mq_m[mt] = m
                    mt += 1
                gate = False
                if ext_gate and mode != 2:
                    cost = (psi[g, bi] if bi >= 0 else 0.0) + (psi[g, qi] if qi >= 0 else 0.0)
                    gate = _client_mu(client[k], pair[k], cs, cw, k_prior, w0, pair_vol, as_sqrt) > cost
                if mode == 2 or gate:
                    for i in range(d):
                        disp[i] = tra[i] + per[i]
                    if bi >= 0:
                        _hedge2(q, bi, s * z[k], psi[g, bi], eta[bi], kappa[bi], theta_p, dt_h, acc, tra, per, inv_acc)
                    if qi >= 0:
                        _hedge2(q, qi, -s * z[k] * price[k] / m, psi[g, qi], eta[qi], kappa[qi], theta_p, dt_h, acc,
                                tra, per, inv_acc)
                    for i in range(d):
                        disp[i] = tra[i] + per[i]
        gr = max(g - lat, 0)
        for i in range(d):
            disp_ref[i] = hist[gr % (lat + 1), i] if g - lat >= 0 else 0.0
        while ev < n and row[ev] == g:
            k = ev
            ev += 1
            gate = 1.0
            if rep_g != 0.0:
                gate = np.exp(-rep_g * rep[tier[k]])
            if wr_alpha[tier[k]] > 0.0:
                t_k = tier[k]
                gate *= wr_gmin[t_k] + (1.0 - wr_gmin[t_k]) / (1.0 + np.exp(-wr_ups[t_k] * (wr[t_k] - wr_r0[t_k])))
            if gate < 1.0 and u_rep[k] >= gate:
                status[k] = 3
                continue
            if hk_on:
                exc[tier[k]] += 1.0
                if vr_on == 2:
                    _vr_set(a, b, exc, hk_mu0, hk_branch, hk_decay, lam_bar, a_grid[0], b_grid[0], vr_w, vr_v, vr_w2,
                            vr_v2, vr_eps)
                    if sig_on:
                        for i in range(d):
                            b[i] -= sig_adj[i] / sig_h
            bi, qi = pair_base[pair[k]], pair_quote[pair[k]]
            if skew and rd_rho[tier[k]] > 0.0 and not flat[tier[k]]:
                aqd = 0.0
                if bi >= 0:
                    for j in range(d):
                        aqd -= a[bi, j] * q[j]
                if qi >= 0:
                    for j in range(d):
                        aqd += a[qi, j] * q[j]
                if side[k] * aqd < 0.0 and u_flip[k] < rd_rho[tier[k]] * 2.0 * abs(aqd) / rd_sref:
                    side[k] = -side[k]             # a reader takes the side the shown skew says will hurt the desk
            s, zz = side[k], z[k]
            p = 0.0
            if skew and nv_on:
                if bi >= 0:
                    p += (_tab(nv_v, bi, q[bi], tra[bi], nv_q0, nv_dq, nv_x0[bi], nv_dx[bi], nv_nx[bi], True)
                          - _tab(nv_v, bi, q[bi] - s * zz, tra[bi], nv_q0, nv_dq, nv_x0[bi], nv_dx[bi], nv_nx[bi],
                                 True)) / zz
                if qi >= 0:
                    p += (_tab(nv_v, qi, q[qi], tra[qi], nv_q0, nv_dq, nv_x0[qi], nv_dx[qi], nv_nx[qi], True)
                          - _tab(nv_v, qi, q[qi] + s * zz, tra[qi], nv_q0, nv_dq, nv_x0[qi], nv_dx[qi], nv_nx[qi],
                                 True)) / zz
            elif skew:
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
                if flat[tier[k]]:
                    vaq = 0.0                      # zero-inventory pricing for this tier
                p = (2.0 * vaq + vav + vb) / zz
                if bi >= 0:
                    p -= s * b0[bi] * tra[bi]
                if qi >= 0:
                    p += s * b0[qi] * tra[qi]
                if lq_on:
                    if bi >= 0:
                        w_x = 0.0
                        for j in range(d):
                            w_x += lq_qx[bi, j] * tra[j]
                        p -= s * w_x
                    if qi >= 0:
                        w_x = 0.0
                        for j in range(d):
                            w_x += lq_qx[qi, j] * tra[j]
                        p += s * w_x
            if rl_on:
                _rl_act(g, n_rows, step_s, s, zz, tier[k], p, mu[k], rl_pscale[k], q, rl_sigma, rl_par, rl_std,
                        rl_eps[k], rl_times, rl_x, rl_s, rl_a)
                if rl_log:
                    rl_gaps[k] = rl_x
                    rl_sc[k] = rl_s
                    rl_act[k] = rl_a
                    rl_cum[k, 0] = spread + inv_acc[0] - acc[0] - (acc[1] + acc[3])
                    rl_cum[k, 1] = rl_risk
                    rl_dec[k] = True
                p = (p * np.exp(min(max(rl_a[1], -LOG_SKEW_MAX), LOG_SKEW_MAX))
                     + min(max(rl_a[0], -OFFSET_MAX), OFFSET_MAX) * rl_pscale[k])
                ch = 2 * tier[k] + (0 if s > 0 else 1)
                if ch < RL_C:
                    rl_times[ch, rl_head[ch]] = g * step_s
                    rl_head[ch] = (rl_head[ch] + 1) % RL_L
            x = p + (_client_mu(client[k], pair[k], cs, cw, k_prior, w0, pair_vol, as_sqrt) if learn else mu[k])
            if hr_kappa[tier[k]] != 0.0:
                x -= hr_kappa[tier[k]] * (hr_target[tier[k]] - wr[tier[k]])
            if ll_opt and ll[k] and ll_mode == 2:
                r_t = rep[tier[k]]
                w_r = _interp_r(ll_w[tier[k]], r_t)
                wa = _interp_r(ll_w[tier[k]], (1.0 - rep_rho) * r_t)
                wj = _interp_r(ll_w[tier[k]], (1.0 - rep_rho) * r_t + rep_rho)
                dl, tol_use[k], _ = best_quote(alpha_d[k], beta_d[k], x + (w_r - wa) / zz, wj - w_r, zz, ll_m[k],
                                               ll_nu[k])
            else:
                dl = x + (1.0 + _w_exp(-(1.0 + alpha_d[k] + beta_d[k] * x))) / beta_d[k]
            r = _mid2(value, gr, bi, qi, disp_ref)
            if ref_on:
                price[k] = r * (1.0 + ref_shift[k] * 1e-4) * (1.0 + s * dl * 1e-4)
            else:
                price[k] = r * (1.0 + s * dl * 1e-4)
            ref[k] = r
            delta[k] = dl
            d_eff = s * (price[k] / _mid2(value, g, bi, qi, disp) - 1.0) * 1e4
            hit = u[k] < 1.0 / (1.0 + np.exp(alpha_t[k] + beta_t[k] * d_eff))
            if wr_alpha[tier[k]] > 0.0:
                wr[tier[k]] = (1.0 - wr_alpha[tier[k]]) * wr[tier[k]] + wr_alpha[tier[k]] * (1.0 if hit else 0.0)
            if hit:
                if ll[k]:
                    exec_row[k] = g + hold
                    pend[tail] = k
                    tail += 1
                else:
                    exec_row[k] = g
                    status[k] = 1
                    m = _mid2(value, g, bi, qi, disp)
                    if bi >= 0:
                        q[bi] -= s * zz
                    if qi >= 0:
                        q[qi] += s * zz * price[k] / m
                    pnl[k] = s * (price[k] / m - 1.0) * 1e4 * zz
                    spread += pnl[k]
                    if br_on:
                        _filter_fill(br_s, br_gain, br_w[tier[k]], bi, qi, -s * zz, s * zz * price[k] / m)
                    if sig_on:
                        _signal(sig, bi, qi, s, mu[k])
                    if learn:
                        mq[mt] = k
                        mq_m[mt] = m
                        mt += 1
                    gate = False
                    if ext_gate and mode != 2:
                        cost = (psi[g, bi] if bi >= 0 else 0.0) + (psi[g, qi] if qi >= 0 else 0.0)
                        gate = _client_mu(client[k], pair[k], cs, cw, k_prior, w0, pair_vol, as_sqrt) > cost
                    if mode == 2 or gate:
                        if bi >= 0:
                            _hedge2(q, bi, s * zz, psi[g, bi], eta[bi], kappa[bi], theta_p, dt_h, acc, tra, per,
                                    inv_acc)
                        if qi >= 0:
                            _hedge2(q, qi, -s * zz * price[k] / m, psi[g, qi], eta[qi], kappa[qi], theta_p, dt_h, acc,
                                    tra, per, inv_acc)
                        for i in range(d):
                            disp[i] = tra[i] + per[i]
        if g % hedge_every == 0:
            if br_on and mode == 0:
                jb = min(g // hedge_every, n_br - 1)
                for i in range(d):
                    br_amt = (br_cs[jb, i] * br_s[i] + br_cq[jb, i] * q[i] + br_c0[jb, i]) * dt_h
                    if br_amt != 0.0:
                        _hedge2(q, i, br_amt, psi[g, i], eta[i], kappa[i], theta_p, dt_h, acc, tra, per, inv_acc)
            elif nv_on and mode == 0:
                for i in range(d):
                    nv_amt[i] = _tab(nv_u, i, q[i], tra[i], nv_q0, nv_dq, nv_x0[i], nv_dx[i], nv_nx[i], False) * dt_h
                for i in range(d):
                    if nv_amt[i] != 0.0:
                        _hedge2(q, i, nv_amt[i], psi[g, i], eta[i], kappa[i], theta_p, dt_h, acc, tra, per, inv_acc)
            elif lq_on and mode == 0:
                for i in range(d):
                    c = lq_c0[i]
                    for j in range(d):
                        c += lq_cq[i, j] * q[j]
                    for j in range(d):
                        c += lq_cx[i, j] * tra[j]
                    lq_c[i] = c
                    vh[i] = 0.0
                for _ in range(50):
                    change = 0.0
                    for i in range(d):
                        c = lq_c[i]
                        for j in range(d):
                            if j != i:
                                c -= 2.0 * lq_h[i, j] * vh[j]
                        x = abs(c) - psi[g, i]
                        new = np.sign(c) * x / (2.0 * lq_h[i, i]) if x > 0.0 else 0.0
                        change = max(change, abs(new - vh[i]))
                        vh[i] = new
                    if change < 1e-10:
                        break
                for i in range(d):
                    if vh[i] != 0.0:
                        _hedge2(q, i, vh[i], psi[g, i], eta[i], kappa[i], theta_p, dt_h, acc, tra, per, inv_acc)
            elif mode == 0:
                for i in range(d):
                    vh[i] = 0.0
                for _ in range(50):
                    change = 0.0
                    for i in range(d):
                        c = 0.5 * b[i] - a[i, i] * vh[i] + 0.5 * b0[i] * tra[i] - 0.5 * keff[i] * q[i]
                        for j in range(d):
                            c += a[i, j] * (q[j] + vh[j])
                        x = abs(c) - 0.5 * psi[g, i]
                        new = -np.sign(c) * x / (a[i, i] + eta[i] / dt_h + 0.5 * kappa[i]) if x > 0.0 else 0.0
                        change = max(change, abs(new - vh[i]))
                        vh[i] = new
                    if change < 1e-10:
                        break
                if ro_on:
                    for i in range(d):
                        if ro_cap[i] > 0.0:
                            t_i = q[i] + vh[i]
                            if t_i > ro_cap[i]:
                                vh[i] = ro_cap[i] - q[i]
                            elif t_i < -ro_cap[i]:
                                vh[i] = -ro_cap[i] - q[i]
                for i in range(d):
                    if vh[i] != 0.0:
                        _hedge2(q, i, vh[i], psi[g, i], eta[i], kappa[i], theta_p, dt_h, acc, tra, per, inv_acc)
            elif mode == 1:
                for i in range(d):
                    if abs(q[i]) > limit:
                        _hedge2(q, i, -q[i], psi[g, i], eta[i], kappa[i], theta_p, dt_h, acc, tra, per, inv_acc)
            elif mode == 3:
                j = g // hedge_every
                if j < sched.shape[0]:
                    for i in range(d):
                        if sched[j, i] != 0.0:
                            _hedge2(q, i, sched[j, i], psi[g, i], eta[i], kappa[i], theta_p, dt_h, acc, tra, per,
                                    inv_acc)
        if rl_on:
            rl_risk += _quad(q, rl_sigma) * step_s
        for i in range(d):
            hist[g % (lat + 1), i] = tra[i] + per[i]
        if g % snap_every == 0:
            j = g // snap_every
            snap_q[j] = q
            snap_pnl[j, 0] = spread
            snap_pnl[j, 1] = inv_acc[0]
            snap_pnl[j, 2] = -acc[0]
            snap_pnl[j, 3] = -(acc[1] + acc[3])
    if rl_on:
        rl_end[0] = spread + inv_acc[0] - acc[0] - (acc[1] + acc[3])
        rl_end[1] = rl_risk
    disp_end = tra + per
    return (status, delta, exec_row, pnl, snap_q, snap_pnl, spread, inv_acc[0], acc[0], acc[1] + acc[3], acc[2], q,
            disp_end, acc[3])
