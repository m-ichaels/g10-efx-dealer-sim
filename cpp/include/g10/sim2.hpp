// g10/sim2.hpp: the extended event loop (M1, M6, M8, M11) in C++20, ported statement for statement from
// g10desk/sim2.py (numba): run2 and its helpers.
//
// Ported functions (numba name -> here): _eff -> eff, _mid2 -> mid2, _hedge2 -> hedge2, _client_mu -> client_mu,
// _signal -> signal, _tab -> tab, _filter_fill -> filter_fill, _quad -> quad, _rl_act -> rl_act, _vr_set -> vr_set,
// run2 -> run2; from g10desk/lastlook_hjb.py: _phi -> ll_phi, _cdf -> ll_cdf, increment -> ll_increment,
// best_eps -> ll_best_eps, _value -> ll_value, best_quote -> ll_best_quote, _interp_r -> ll_interp_r; from
// g10desk/hsn.py: _softplus -> hsn_softplus, nb_mean -> hsn_nb_mean, with the constants C, P, L, N_SCALAR, N_IN, HID,
// N_ACT, OFFSET_MAX, LOG_SKEW_MAX, LOG_STD_IDX and RISK_SCALE (RL_* below). _w_exp is not repeated: it is w_exp in
// g10/sim.hpp, which this header includes (together with div, floordiv, snapshot_count, np_sign and the ZeroDivision
// error).
// Source of the port: g10desk/sim2.py as of 2 Nov 2026, sha256 319bc513e7ac39d2c60175c76f2e43c9e4399df834f97db47a26405b6fe926cf
// (with LF line ends; the 126-argument version, which ends with ll_nu, br_on, br_cs, br_cq, br_c0, br_gain, br_decay,
// br_drift, br_w, rl_on, rl_par, rl_eps, rl_sigma, rl_pscale, rl_log, rl_gaps, rl_sc, rl_act, rl_cum, rl_dec, rl_end,
// ref_on, ref_shift, lq_on, lq_qx, lq_h, lq_cq, lq_cx, lq_c0, ro_on, ro_keep, ro_var, ro_vcap, ro_dd, ro_dmult, ro_ev,
// ro_cap, ro_ba; its run2 returns sim.run's twelve items, then the final displacement and the book-walking cost),
// g10desk/lastlook_hjb.py, sha256 842ce3c2e84ad874c8f18e8d6857fe05cfccb2c0db588111e72bb5d29e10d22b, and g10desk/hsn.py, sha256 d3926d0bacc1276edc3a9cdb05a8b6eba2daa9f7e8bd3e0f42847b47875d46ec.
// If any of them changes, change this file in the same way and rerun tests/test_core2.py.
//
// The reasons the results match the numba loop bit for bit are those recorded at the top of g10/sim.hpp and in
// cpp/README.md, and they apply here unchanged: every expression keeps the order of operations of its Python line
// (a chain such as `value[g, i] / value[g - 1, i] * (1 + ...) / (1 + old ...)` is ((a / b) * c) / e, and `-s * z` negates
// the int64 side before the product, so it is static_cast<double>(-s) * z), every loop runs the same iterations with the
// same stopping rule, max / np.sign / np.maximum are written out with numba's semantics, there is no fused multiply-add
// or reassociation (/fp:precise, no /arch:AVX2), and exp, log, log1p come from the same UCRT. The reductions (aq, c, the
// acc and inv sums, the Hawkes excitation) stay sequential. The row counters g % hedge_every, g // hedge_every,
// g % snap_every, g // snap_every and the ring-buffer slots g % (lat + 1) and (g - lat) % (lat + 1) are kept by counting
// instead of dividing (integer-only bookkeeping, no floating-point effect).
//
// Array expressions that numba fuses into one loop (hk_fade = exp(-hk_decay * step_s) and
// lam_bar = hk_mu0 / np.maximum(1 - hk_branch, 1e-12)) are evaluated per element in the same order; ufunc division does
// not check for a zero divisor (np.maximum keeps the divisor at 1e-12 or more), scalar division does and is div() here.
// vr_set keeps the loop nesting of _vr_set (tier, row, column; then tier pair, row, column), so each element of A and B
// receives its terms in the same order, and its `e2 != 0` skip of a vanishing second-order product.
//
// The last-look optimum (ll_*) needs exp, sqrt and erfc: exp is the UCRT's, as everywhere here, numba's math.exp being
// the llvm.exp intrinsic, which LLVM lowers to a call of that exp; math.erfc is an external call to the C library's
// erfc, the UCRT's again; sqrt is correctly rounded on both sides. The golden-section and bisection loops run the same
// iterations (90 and 80, and the doubling of the bracket's end) in the same order, with the tuple assignments of the
// Python code written as the equivalent sequence of single assignments. numba's builtin min and max (nb_min, nb_max)
// keep the first argument unless the second is strictly smaller (greater).
//
// The Hawkes-structured network (F11, hsn_nb_mean) adds tanh and log1p, which numba calls through the C library
// (math.tanh and math.log1p are external calls to the UCRT's), exp (the llvm.exp intrinsic, the UCRT's again) and np.log
// and np.sqrt; its sums run in the order of the Python loops (the filter's L arrivals, then each layer's inputs). Its
// six log and end arrays (rl_gaps, rl_sc, rl_act, rl_cum, rl_dec, rl_end) are outputs written into the caller's arrays in
// place, as numba writes them: the binding passes their data pointers, never copies. numba's guards stay guards rather
// than refusals: a tier beyond the scalar state's one-hot (6 + t_k < N_SCALAR) or the channels (ch < C) is skipped.
//
// What differs from numba is only what numba leaves undefined: validate2() refuses inputs on which the numba loop would
// index out of bounds (see there). A float division by exactly 0.0 raises ZeroDivisionError in both.
#pragma once

#include <limits>

#include "g10/sim.hpp"

namespace g10 {

// numba's np.maximum on two floats (numba/np/npyfuncs.py np_real_maximum_impl): NaN wins, else x if x >= y else y.
inline double np_maximum(double x, double y) {
    if (x != x) return x;
    if (y != y) return y;
    return x >= y ? x : y;
}

// numba's builtin max and min of two numbers (numba/cpython/builtins.py do_minmax, which reproduces Python's algorithm):
// the second argument replaces the first only if it is strictly greater (smaller), so a NaN first argument stays and a
// NaN second one never wins, and of -0.0 and 0.0 the first is kept.
inline double nb_max(double x, double y) { return y > x ? y : x; }
inline double nb_min(double x, double y) { return y < x ? y : x; }
inline i64 nb_min(i64 x, i64 y) { return y < x ? y : x; }

// _eff: currency i's USD value at row g with the desk's own price displacement (bp) applied.
inline double eff(const double* value, i64 d, i64 g, i64 i, const double* disp) {
    return value[g * d + i] * (1.0 + disp[i] * 1e-4);
}

// _mid2: the pair's mid at row g from the displaced currency values (index -1 is USD itself, worth 1).
inline double mid2(const double* value, i64 d, i64 g, i64 bi, i64 qi, const double* disp) {
    const double vb = bi >= 0 ? eff(value, d, g, bi, disp) : 1.0;
    const double vq = qi >= 0 ? eff(value, d, g, qi, disp) : 1.0;
    return div(vb, vq);
}

// _hedge2: trade v of currency i against USD: costs, then the price displacement and the revaluation of the position.
// acc = {half-spread cost, temporary (eta) cost, volume, book-walking cost}; inv_acc is the one-element array of numba.
inline void hedge2(double* q, i64 i, double v, double psi_gi, double eta_i, double kappa_i, double theta_p, double dt_h,
                   double* acc, double* tra, double* per, double& inv_acc) {
    q[i] += v;
    acc[0] += psi_gi * std::fabs(v);
    acc[1] += div(eta_i * v * v, dt_h);
    acc[2] += std::fabs(v);
    if (kappa_i != 0.0) {
        acc[3] += 0.5 * kappa_i * v * v;
        const double old = tra[i] + per[i];
        tra[i] += (1.0 - theta_p) * kappa_i * v;
        per[i] += theta_p * kappa_i * v;
        const double ratio = div(1.0 + (tra[i] + per[i]) * 1e-4, 1.0 + old * 1e-4);
        inv_acc += q[i] * (ratio - 1.0) * 1e4;
        q[i] *= ratio;
    }
}

// _client_mu: expected adverse move (bp) of a fill from client c in pair pr: the posterior mean of the client's
// normalised markout (prior k_prior[c] with weight w0, then its own fills cs / cw) times the pair's volatility over the
// horizon. max(k, 0.0) is numba's: the second argument wins only if it is strictly greater.
inline double client_mu(i64 c, i64 pr, const double* cs, const double* cw, const double* k_prior, double w0,
                        const double* pair_vol, double as_sqrt) {
    const double k = div(w0 * k_prior[c] + cs[c], w0 + cw[c]);
    const double kp = (0.0 > k) ? 0.0 : k;
    return kp * pair_vol[pr] * as_sqrt;
}

// Everything run2() reads. Arrays are row-major and contiguous: value and psi are (n_rows, d), a is (d, d), sched is
// (sched_rows, sched_cols), a_grid (n_grid, d, d), b_grid (n_grid, d), vr_w (n_tiers, d, d), vr_v (n_tiers, d),
// vr_w2 (n_tiers, n_tiers, d, d), vr_v2 (n_tiers, n_tiers, d), ab_a (n_slots, d, d), ab_b (n_slots, d), nv_v and nv_u
// (d, nq, nx), ll_w (n_tiers, n_r); the per-request arrays (ll_m and ll_nu among them) have n entries, the per-tier
// arrays n_tiers, the per-currency ones (nv_x0, nv_dx, nv_nx) d; pair_base and pair_quote have n_pairs entries (-1 marks
// USD).
struct Inputs2 {
    // the arguments of sim.run (same names), with u_rep and tier (per request) after u
    const double* value = nullptr;
    const double* psi = nullptr;
    i64 n_rows = 0, d = 0;
    i64 n = 0;
    const i64* row = nullptr;
    const i64* pair = nullptr;
    const i64* side = nullptr;
    const double* z = nullptr;
    const double* u = nullptr;
    const double* u_rep = nullptr;
    const i64* tier = nullptr;
    const double* alpha_d = nullptr;
    const double* beta_d = nullptr;
    const double* alpha_t = nullptr;
    const double* beta_t = nullptr;
    const double* mu = nullptr;
    const bool* ll = nullptr;
    const double* tol = nullptr;
    const i64* pair_base = nullptr;
    const i64* pair_quote = nullptr;
    i64 n_pairs = 0;
    const double* a = nullptr;
    const double* b = nullptr;
    const double* eta = nullptr;
    bool skew = false;
    i64 mode = 0;
    double limit = 0.0;
    i64 hedge_every = 1, lat = 0, hold = 0;
    double step_s = 0.0;
    i64 snap_every = 1;
    // impact (per currency, bp per USD m), reputation, last-look protocol, scheduled hedging, transient-impact policy
    const double* kappa = nullptr;
    double rho_t = 0.0, theta_p = 0.0;
    i64 ll_mode = 1;
    double rep_rho = 0.0, rep_g = 0.0;
    i64 n_tiers = 0;
    const double* sched = nullptr;
    i64 sched_rows = 0, sched_cols = 0;
    const double* b0 = nullptr;
    const double* keff = nullptr;
    // client learning and the externalisation gate
    const i64* client = nullptr;
    const double* k_prior = nullptr;
    i64 n_clients = 0;
    double w0 = 0.0;
    const double* pair_vol = nullptr;
    i64 n_pair_vol = 0;
    i64 as_rows = 0;
    double as_sqrt = 0.0;
    bool learn = false, ext_gate = false;
    // Hawkes-memory quoting
    bool hk_on = false;
    const double* hk_decay = nullptr;
    const double* hk_branch = nullptr;
    const double* hk_mu0 = nullptr;
    const double* hk_weight = nullptr;
    const double* a_grid = nullptr;
    const double* b_grid = nullptr;
    const double* x_grid = nullptr;
    i64 n_grid = 0;
    // win-ratio gate and hit-ratio targeting
    const double* wr_alpha = nullptr;
    const double* wr_gmin = nullptr;
    const double* wr_ups = nullptr;
    const double* wr_r0 = nullptr;
    const double* wr_init = nullptr;
    const double* hr_kappa = nullptr;
    const double* hr_target = nullptr;
    // the desk's own fills as a signal (M9b): sig_k is (d, d), read only with sig_on
    bool sig_on = false;
    double sig_h = 0.0;
    const double* sig_k = nullptr;
    // skew readers and flat ladders (M9): u_flip has n entries (read only when a tier reads), rd_rho and flat n_tiers
    const double* u_flip = nullptr;
    const double* rd_rho = nullptr;
    double rd_sref = 1.0;
    const bool* flat = nullptr;
    // Volterra-Riccati quoting (M8 in full), read only with hk_on and vr_on != 0: vr_on 0 off, 1 the forecast from the
    // memory before the request (recomputed at the start of every row), 2 also after each request has raised its tier's
    // memory (state feedback). A = a_grid[0] + sum_t eps_t vr_w[t] + sum_ts eps_t eps_s vr_w2[t, s], likewise B.
    i64 vr_on = 0;
    const double* vr_w = nullptr;
    const double* vr_v = nullptr;
    const double* vr_w2 = nullptr;
    const double* vr_v2 = nullptr;
    // A and B through the day (F1), read only with ab_rows > 0: slot j holds the coefficients of row j ab_rows, linear in
    // between, and the last slot after the schedule ends
    i64 ab_rows = 0;
    const double* ab_a = nullptr;
    const double* ab_b = nullptr;
    i64 n_slots = 0;
    // per-currency value and speed tables (F6), read only with nv_on: nv_v and nv_u are (d, nq, nx) (nq and nx of each
    // table kept separately, as _tab reads the shape of the table it is given), on the inventory grid nv_q0 + j nv_dq and
    // each currency's impact grid nv_x0[i] + l nv_dx[i], l < nv_nx[i]
    bool nv_on = false;
    const double* nv_v = nullptr;
    const double* nv_u = nullptr;
    i64 nv_v_nq = 0, nv_v_nx = 0, nv_u_nq = 0, nv_u_nx = 0;
    double nv_q0 = 0.0, nv_dq = 1.0;
    const double* nv_x0 = nullptr;
    const double* nv_dx = nullptr;
    const i64* nv_nx = nullptr;
    // the fair protocol's joint optimum of quote and tolerance (F5), read only with ll_opt: ll_w (n_tiers, ll_n_r) holds
    // each tier's reputation value on [0, 1], ll_m and ll_nu each request's latency-mark mean and s.d. (bp)
    bool ll_opt = false;
    const double* ll_w = nullptr;
    i64 ll_n_r = 0;
    const double* ll_m = nullptr;
    const double* ll_nu = nullptr;
    // filtered-flow hedging (F9, F7), read only with br_on: br_cs, br_cq, br_c0 are (br_n, d), the hedge tables (row j at
    // hedge j, the last row beyond them), br_gain, br_decay, br_drift (d,) the filter, br_w (n_tiers,) each tier's weight
    bool br_on = false;
    const double* br_cs = nullptr;
    const double* br_cq = nullptr;
    const double* br_c0 = nullptr;
    i64 br_n = 0;
    const double* br_gain = nullptr;
    const double* br_decay = nullptr;
    const double* br_drift = nullptr;
    const double* br_w = nullptr;
    // the Hawkes-structured network (F11), read only with rl_on: rl_par (RL_N_PARAMS,), rl_eps (n, 2), rl_sigma (d, d),
    // rl_pscale (n,); with rl_log also the outputs rl_gaps (n, C, L), rl_sc (n, N_SCALAR), rl_act (n, 2), rl_cum (n, 2) and
    // rl_dec (n,), and with rl_on the output rl_end (2,): all written in place into the caller's arrays
    bool rl_on = false;
    const double* rl_par = nullptr;
    const double* rl_eps = nullptr;
    const double* rl_sigma = nullptr;
    const double* rl_pscale = nullptr;
    bool rl_log = false;
    double* rl_gaps = nullptr;
    double* rl_sc = nullptr;
    double* rl_act = nullptr;
    double* rl_cum = nullptr;
    bool* rl_dec = nullptr;
    double* rl_end = nullptr;
    // each request quoted around its reference mid moved by ref_shift[k] bp (the micro-price), read only with ref_on
    bool ref_on = false;
    const double* ref_shift = nullptr;
    // the multi-currency impact-aware rule (g10desk/impact_lq.py), read only with lq_on: lq_qx, lq_h, lq_cq, lq_cx (d, d)
    // and lq_c0 (d,)
    bool lq_on = false;
    const double* lq_qx = nullptr;
    const double* lq_h = nullptr;
    const double* lq_cq = nullptr;
    const double* lq_cx = nullptr;
    const double* lq_c0 = nullptr;
    // the risk layer (g10desk/overlay.py), read only with ro_on: ro_var, ro_cap, ro_ba (d,) and ro_ev (n_rows,)
    bool ro_on = false;
    double ro_keep = 1.0;
    const double* ro_var = nullptr;
    double ro_vcap = 1.0;
    double ro_dd = 0.0;
    double ro_dmult = 1.0;
    const double* ro_ev = nullptr;
    const double* ro_cap = nullptr;
    const double* ro_ba = nullptr;
};

// Output buffers, allocated by the caller (status/delta/exec_row/pnl: n entries; snap_q: snapshot_count x d;
// snap_pnl: snapshot_count x 4; q and disp_end: d) and filled completely by run2(). hedge_impact is acc[1] + acc[3]
// (temporary cost plus book-walking cost), as numba returns it; book_cost is acc[3] alone.
struct Outputs2 {
    std::int8_t* status = nullptr;
    double* delta = nullptr;
    i64* exec_row = nullptr;
    double* pnl = nullptr;
    double* snap_q = nullptr;
    double* snap_pnl = nullptr;
    double* q = nullptr;
    double* disp_end = nullptr;
    double spread = 0.0, inventory = 0.0, hedge_spread = 0.0, hedge_impact = 0.0, hedge_volume = 0.0, book_cost = 0.0;
};

// The numba loop does no checking and would read out of bounds or divide by an integer zero on these; refuse them
// instead. Indexes that only exist when a feature is on (client, pair_vol with learning or the gate; the grids with
// hk_on) are checked only then.
inline void validate2(const Inputs2& in) {
    auto fail = [](const std::string& msg) { throw std::invalid_argument(msg); };
    if (in.n_rows < 0 || in.d < 0 || in.n < 0 || in.n_pairs < 0 || in.n_tiers < 0 || in.n_clients < 0 ||
        in.n_pair_vol < 0 || in.n_grid < 0 || in.sched_rows < 0)
        fail("negative size");
    if (in.hedge_every < 1) fail("hedge_every must be at least 1");
    if (in.snap_every < 1) fail("snap_every must be at least 1");
    if (in.lat < 0) fail("lat must not be negative");
    for (i64 p = 0; p < in.n_pairs; ++p) {
        if (in.pair_base[p] < -1 || in.pair_base[p] >= in.d) fail("pair_base entries must lie in [-1, d)");
        if (in.pair_quote[p] < -1 || in.pair_quote[p] >= in.d) fail("pair_quote entries must lie in [-1, d)");
    }
    for (i64 k = 0; k < in.n; ++k) {
        if (in.pair[k] < 0 || in.pair[k] >= in.n_pairs) fail("pair entries must lie in [0, len(pair_base))");
        if (in.tier[k] < 0 || in.tier[k] >= in.n_tiers) fail("tier entries must lie in [0, n_tiers)");
    }
    if (in.mode == 3 && in.sched_cols != in.d) fail("sched must have d columns");
    if (in.learn || in.ext_gate) {
        if (in.n_pair_vol < in.n_pairs) fail("pair_vol must have an entry for every pair");
        for (i64 k = 0; k < in.n; ++k)
            if (in.client[k] < 0 || in.client[k] >= in.n_clients) fail("client entries must lie in [0, len(k_prior))");
    }
    if (in.hk_on && in.n_grid < 2) fail("x_grid needs at least two points when hk_on");
    // numba takes any nonzero vr_on as on and only 2 as state feedback; the port is defined for 0, 1 and 2 only
    if (in.vr_on < 0 || in.vr_on > 2) fail("vr_on must be 0, 1 or 2");
    if (in.ab_rows > 0 && in.n_slots < 1) fail("ab_a needs at least one slot when ab_rows > 0");
    if (in.nv_on) {
        // _tab reads a node and the next one on each axis: with fewer than two inventory nodes numba would wrap a negative
        // index; an impact grid of nx nodes needs nx columns, and every currency at least one
        if (in.nv_v_nq < 2 || in.nv_u_nq < 2) fail("nv_v and nv_u need at least two inventory nodes");
        for (i64 i = 0; i < in.d; ++i)
            if (in.nv_nx[i] < 1 || in.nv_nx[i] > in.nv_v_nx || in.nv_nx[i] > in.nv_u_nx)
                fail("nv_nx entries must lie in [1, nx of nv_v and nv_u]");
    }
    if (in.ll_opt && in.ll_mode == 2) {
        // _interp_r reads a node and the next one of the tier's reputation values at R in [0, 1]: R stays there while
        // the rejection rate does (R <- (1 - rho) R + rho (1 - accepted))
        if (in.ll_n_r < 2) fail("ll_w needs at least two reputation nodes");
        if (!(in.rep_rho >= 0.0 && in.rep_rho <= 1.0)) fail("rep_rho must lie in [0, 1] with ll_opt");
    }
    // the hedge tables are read at row min(hedge index, br_n - 1): with no row numba would index below the table
    if (in.br_on && in.br_n < 1) fail("br_cs, br_cq and br_c0 need at least one row when br_on");
    // numba raises ValueError("ro_on applies to a static rule only") on these
    if (in.ro_on && (in.hk_on || in.ab_rows > 0 || in.sig_on || in.vr_on != 0 || in.nv_on || in.br_on || in.lq_on))
        fail("ro_on applies to a static rule only");
}

// numba _signal (M9b): a client's fill of side s (+1 buys the base) whose expected move in the client's favour is w bp
// moves the signal of each of the pair's currencies by +-w, split equally between the two currencies of a cross.
inline void signal(double* sig, i64 bi, i64 qi, double s, double w) {
    const double e = (bi < 0 || qi < 0) ? 1.0 : 0.5;
    if (bi >= 0) sig[bi] += s * w * e;
    if (qi >= 0) sig[qi] -= s * w * e;
}

[[noreturn]] inline void nan_lookup() {
    throw std::domain_error("a NaN inventory or impact state reached a table lookup (numba would index out of bounds)");
}

// numba _tab (F6): currency i's entry of the table t (d, nq, nxm) at inventory q and impact state x, bilinear on the grid
// q0 + j dq (j < nq) by x0 + l dx (l < nx); x is held to its grid, and beyond the inventory grid the edge cell's slope
// continues (extrap) or the edge value holds. nq and nxm are the shape of t (numba reads nq from it); nx is currency
// i's number of impact nodes (1: no x dependence). A NaN state would make numba index out of bounds: refused.
inline double tab(const double* t, i64 nq, i64 nxm, i64 i, double q, double x, double q0, double dq, double x0, double dx,
                  i64 nx, bool extrap) {
    const double fq = div(q - q0, dq);
    const double fqc = nb_min(nb_max(fq, 0.0), static_cast<double>(nq) - 1.0);
    if (fqc != fqc) nan_lookup();
    const i64 j = nb_min(static_cast<i64>(fqc), nq - 2);
    const double wq = fqc - static_cast<double>(j);
    double lo, hi;
    if (nx == 1) {
        lo = t[(i * nq + j) * nxm];
        hi = t[(i * nq + j + 1) * nxm];
    } else {
        const double fx = nb_min(nb_max(div(x - x0, dx), 0.0), static_cast<double>(nx) - 1.0);
        if (fx != fx) nan_lookup();
        const i64 l = nb_min(static_cast<i64>(fx), nx - 2);
        const double wx = fx - static_cast<double>(l);
        const double* r0 = t + (i * nq + j) * nxm + l;
        const double* r1 = t + (i * nq + j + 1) * nxm + l;
        lo = r0[0] * (1.0 - wx) + r0[1] * wx;
        hi = r1[0] * (1.0 - wx) + r1[1] * wx;
    }
    double val = lo * (1.0 - wq) + hi * wq;
    if (extrap && fq != fqc) val += (hi - lo) * (fq - fqc);
    return val;
}

// numba _vr_set (M8 in full): the Volterra-Riccati coefficients from the tracked memory. Each tier's intensity ratio
// deviation is eps_t = lambda_t / lambar_t - 1 (0 for a tier with lam_bar <= 0), A = a0 + sum_t eps_t vr_w[t] +
// sum_ts eps_t eps_s vr_w2[t, s], likewise B (with vr_v and vr_v2). a (d, d) and b (d,) are written in place from
// a0 (d, d) and b0 (d,), eps (n_t,) is the scratch array of the deviations; n_t and d are the shape of vr_v. The first-
// order terms of a tier are added in tier order, the second-order ones in pair order (t outer, s inner), and a pair
// whose product eps_t eps_s is exactly 0 is skipped, as in the numba helper.
inline void vr_set(double* a, double* b, const double* exc, const double* hk_mu0, const double* hk_branch,
                   const double* hk_decay, const double* lam_bar, const double* a0, const double* b0,
                   const double* vr_w, const double* vr_v, const double* vr_w2, const double* vr_v2, double* eps,
                   i64 n_t, i64 d) {
    for (i64 i = 0; i < d; ++i) {
        b[i] = b0[i];
        for (i64 j = 0; j < d; ++j) a[i * d + j] = a0[i * d + j];
    }
    for (i64 t = 0; t < n_t; ++t) {
        eps[t] = 0.0;
        if (lam_bar[t] > 0.0) {
            eps[t] = div(hk_mu0[t] + hk_branch[t] * hk_decay[t] * exc[t], lam_bar[t]) - 1.0;
            for (i64 i = 0; i < d; ++i) {
                b[i] += eps[t] * vr_v[t * d + i];
                for (i64 j = 0; j < d; ++j) a[i * d + j] += eps[t] * vr_w[(t * d + i) * d + j];
            }
        }
    }
    for (i64 t = 0; t < n_t; ++t) {
        for (i64 s = 0; s < n_t; ++s) {
            const double e2 = eps[t] * eps[s];
            if (e2 != 0.0) {
                for (i64 i = 0; i < d; ++i) {
                    b[i] += e2 * vr_v2[(t * n_t + s) * d + i];
                    for (i64 j = 0; j < d; ++j) a[i * d + j] += e2 * vr_w2[((t * n_t + s) * d + i) * d + j];
                }
            }
        }
    }
}

// ---- g10desk/lastlook_hjb.py (F5): the joint optimum of quote and slippage tolerance for a last-look request ----------

inline constexpr double LL_PI = 3.141592653589793;                 // math.pi
inline const double LL_GOLD = 0.5 * (std::sqrt(5.0) - 1.0);         // GOLD = 0.5 * (math.sqrt(5.0) - 1.0)

// _phi: the standard normal density.
inline double ll_phi(double x) { return std::exp(-0.5 * x * x) / std::sqrt(2.0 * LL_PI); }

// _cdf: the standard normal distribution function, through erfc.
inline double ll_cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

// increment: G(delta, eps; p, J) of eq. 48.
inline double ll_increment(double delta, double eps, double p, double j, double z, double m, double nu) {
    const double a = div(-eps - m, nu);
    const double b = div(eps - m, nu);
    const double pa = ll_cdf(a), pb = ll_cdf(b);
    const double c = m * (pb - pa) + nu * (ll_phi(a) - ll_phi(b)) + eps * (1.0 - pb);
    return j * pa + z * (delta - p) * (1.0 - pa) + z * c;
}

// best_eps's inner function `slope`: dG/deps at eps = e.
inline double ll_slope(double e, double delta, double p, double j, double z, double m, double nu) {
    const double a = div(-e - m, nu);
    const double b = div(e - m, nu);
    return div(ll_phi(a), nu) * (z * (delta - p - e) - j) + z * (1.0 - ll_cdf(b));
}

// best_eps: argmax over eps >= 0 of G (bisection on dG/deps).
inline double ll_best_eps(double delta, double p, double j, double z, double m, double nu) {
    if (ll_slope(0.0, delta, p, j, z, m, nu) <= 0.0) return 0.0;
    double hi = nb_max(delta - p, 0.0) + 10.0 * nu + 1.0;
    while (ll_slope(hi, delta, p, j, z, m, nu) > 0.0) hi *= 2.0;
    double lo = 0.0;
    for (int it = 0; it < 80; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (ll_slope(mid, delta, p, j, z, m, nu) > 0.0) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

// _value: f(delta) G(delta, eps*(delta)) with the logistic hit curve f, and the tolerance eps* (returned through e).
inline double ll_value(double delta, double alpha, double beta, double p, double j, double z, double m, double nu,
                       double& e) {
    const double f = div(1.0, 1.0 + std::exp(nb_min(alpha + beta * delta, 700.0)));
    e = ll_best_eps(delta, p, j, z, m, nu);
    return f * ll_increment(delta, e, p, j, z, m, nu);
}

// best_quote: (delta*, eps*, f(delta*) G*): the quote (the return value), the tolerance (eps) and the value (val) that
// maximise f(delta) G(delta, eps) (eq. 50), golden section on delta over a bracket wide enough for the logistic curve and
// the latency option. The tuple assignments of the loop (`lo, x1, f1 = x1, x2, f2`) are the same single assignments in
// the order that reads each right-hand side before it is overwritten.
inline double ll_best_quote(double alpha, double beta, double p, double j, double z, double m, double nu, double& eps,
                            double& val) {
    double lo = p + div(j, z) - 10.0 * nu - div(2.0, beta) - std::fabs(m);
    double hi = p + div(20.0, beta) + 10.0 * nu + std::fabs(m);
    double x1 = hi - LL_GOLD * (hi - lo);
    double x2 = lo + LL_GOLD * (hi - lo);
    double unused;
    double f1 = ll_value(x1, alpha, beta, p, j, z, m, nu, unused);
    double f2 = ll_value(x2, alpha, beta, p, j, z, m, nu, unused);
    for (int it = 0; it < 90; ++it) {
        if (f1 < f2) {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + LL_GOLD * (hi - lo);
            f2 = ll_value(x2, alpha, beta, p, j, z, m, nu, unused);
        } else {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - LL_GOLD * (hi - lo);
            f1 = ll_value(x1, alpha, beta, p, j, z, m, nu, unused);
        }
    }
    const double d = 0.5 * (lo + hi);
    val = ll_value(d, alpha, beta, p, j, z, m, nu, eps);
    return d;
}

// _interp_r: the linear interpolation of the tier's values w (size nodes on [0, 1]) at the score r. A NaN score would
// make numba index out of bounds: refused.
inline double ll_interp_r(const double* w, i64 size, double r) {
    const double pos = r * static_cast<double>(size - 1);
    if (pos != pos) nan_lookup();
    const i64 i = nb_min(static_cast<i64>(pos), size - 2);
    const double f = pos - static_cast<double>(i);
    return w[i] * (1.0 - f) + w[i + 1] * f;
}

// ---- g10desk/hsn.py (F11): the Hawkes-structured network's forward pass, and the helpers of F9, F7 and F11 ---------------

inline constexpr i64 RL_C = 12, RL_P = 2, RL_L = 32;                // channels (tier x side), filter modes, arrivals kept
inline constexpr i64 RL_N_SCALAR = 12;                              // N_SCALAR: the scalar state
inline constexpr i64 RL_N_IN = RL_C * RL_P + RL_N_SCALAR;           // N_IN
inline constexpr i64 RL_HID = 32;                                   // HID
inline constexpr i64 RL_N_ACT = 2;                                  // N_ACT
inline constexpr double RL_OFFSET_MAX = 1.0;                        // OFFSET_MAX
inline constexpr double RL_LOG_SKEW_MAX = 1.0986122886681098;       // LOG_SKEW_MAX = float(np.log(3.0))
inline constexpr double RL_RISK_SCALE = 1000.0;                     // RISK_SCALE
// LOG_STD_IDX: where the log standard deviation sits in the flat parameter vector (after the policy network)
inline constexpr i64 RL_LOG_STD_IDX =
    2 * RL_C * RL_P + RL_N_IN * RL_HID + RL_HID + RL_HID * RL_HID + RL_HID + RL_HID * RL_N_ACT + RL_N_ACT;
// n_params(): the policy network and log_std, then the value network (which the simulator does not read)
inline constexpr i64 RL_N_PARAMS =
    RL_LOG_STD_IDX + 1 + (RL_N_IN * RL_HID + RL_HID + RL_HID * RL_HID + RL_HID + RL_HID + 1);

// _softplus: ln(1 + e^x), written to avoid overflow.
inline double hsn_softplus(double x) { return x > 0.0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }

// nb_mean: the policy's mean action out (2,) for one decision: gaps (C, L) seconds since each channel's last L arrivals
// (inf where absent), scalars (N_SCALAR,), par the flat parameters. The sums keep the Python loops' order.
inline void hsn_nb_mean(const double* par, const double* gaps, const double* scalars, double* out) {
    const i64 cp = RL_C * RL_P;
    const double* a_raw = par;
    const double* b_raw = par + cp;
    i64 o = 2 * cp;
    double x[RL_N_IN];
    for (i64 c = 0; c < RL_C; ++c) {
        for (i64 j = 0; j < RL_P; ++j) {
            const double al = hsn_softplus(a_raw[c * RL_P + j]);
            const double be = hsn_softplus(b_raw[c * RL_P + j]);
            double s = 0.0;
            for (i64 l = 0; l < RL_L; ++l) {
                const double g = gaps[c * RL_L + l];
                if (g < 1e300) s += std::exp(-be * g);
            }
            x[c * RL_P + j] = al * s;
        }
    }
    for (i64 i = 0; i < RL_N_SCALAR; ++i) x[cp + i] = scalars[i];
    const double* w1 = par + o;
    o += RL_N_IN * RL_HID;
    const double* b1 = par + o;
    o += RL_HID;
    const double* w2 = par + o;
    o += RL_HID * RL_HID;
    const double* b2 = par + o;
    o += RL_HID;
    const double* w3 = par + o;
    o += RL_HID * RL_N_ACT;
    const double* b3 = par + o;
    double z1[RL_HID];
    for (i64 k = 0; k < RL_HID; ++k) {
        double s = b1[k];
        for (i64 i = 0; i < RL_N_IN; ++i) s += x[i] * w1[i * RL_HID + k];
        z1[k] = std::tanh(s);
    }
    double z2[RL_HID];
    for (i64 k = 0; k < RL_HID; ++k) {
        double s = b2[k];
        for (i64 i = 0; i < RL_HID; ++i) s += z1[i] * w2[i * RL_HID + k];
        z2[k] = std::tanh(s);
    }
    for (i64 a = 0; a < RL_N_ACT; ++a) {
        double s = b3[a];
        for (i64 i = 0; i < RL_HID; ++i) s += z2[i] * w3[i * RL_N_ACT + a];
        const double u = div(1.0, 1.0 + std::exp(-s));
        out[a] = (2.0 * u - 1.0) * (a == 0 ? RL_OFFSET_MAX : RL_LOG_SKEW_MAX);
    }
}

// _filter_fill (F9, F7): a fill's changes of the desk's legs, weighted by its tier's w, into its currencies' signals.
inline void filter_fill(double* sig, const double* gain, double w, i64 bi, i64 qi, double base_change,
                        double quote_change) {
    if (bi >= 0) sig[bi] += gain[bi] * w * base_change;
    if (qi >= 0) sig[qi] += gain[qi] * w * quote_change;
}

// _quad: q' sigma q.
inline double quad(const double* q, i64 d, const double* sigma) {
    double s = 0.0;
    for (i64 i = 0; i < d; ++i)
        for (i64 j = 0; j < d; ++j) s += q[i] * sigma[i * d + j] * q[j];
    return s;
}

// _rl_act (F11): the state and action of one request. Fills gaps (C, L) with the seconds since each channel's last L
// requests (times holds their arrival times, -inf where absent), sc with the scalar state, and out with the network's
// mean action plus stdv times the draws eps (2,). t_k is the request's tier, pscale its pair's spread scale.
inline void rl_act(i64 g, i64 n_rows, double step_s, i64 s, double zz, i64 t_k, double p, double mu_k, double pscale,
                   const double* q, i64 d, const double* sigma, const double* par, double stdv, const double* eps,
                   const double* times, double* gaps, double* sc, double* out) {
    const double t_now = static_cast<double>(g) * step_s;
    for (i64 c = 0; c < RL_C; ++c)
        for (i64 l = 0; l < RL_L; ++l) gaps[c * RL_L + l] = t_now - times[c * RL_L + l];
    for (i64 i = 0; i < RL_N_SCALAR; ++i) sc[i] = 0.0;
    sc[0] = static_cast<double>(s);
    sc[1] = std::log(zz);
    sc[2] = div(p, pscale);
    sc[3] = div(mu_k, pscale);
    sc[4] = std::sqrt(nb_max(quad(q, d, sigma), 0.0) * 3600.0) / RL_RISK_SCALE;
    sc[5] = static_cast<double>(g) / static_cast<double>(n_rows);
    if (6 + t_k < RL_N_SCALAR) sc[6 + t_k] = 1.0;
    hsn_nb_mean(par, gaps, sc, out);
    out[0] += stdv * eps[0];
    out[1] += stdv * eps[1];
}

inline void run2(const Inputs2& in, Outputs2& out) {
    validate2(in);
    const i64 n_rows = in.n_rows, d = in.d, n = in.n, n_tiers = in.n_tiers;
    const double* value = in.value;
    const double* psi = in.psi;
    const double* eta = in.eta;
    const double* kappa = in.kappa;
    const double* b0 = in.b0;
    const double* keff = in.keff;
    const i64 mode = in.mode, ll_mode = in.ll_mode, vr_on = in.vr_on, ab_rows = in.ab_rows, n_slots = in.n_slots;
    const bool skew = in.skew, learn = in.learn, ext_gate = in.ext_gate, hk_on = in.hk_on, nv_on = in.nv_on,
               ll_opt = in.ll_opt, br_on = in.br_on, rl_on = in.rl_on, ref_on = in.ref_on, lq_on = in.lq_on,
               ro_on = in.ro_on;
    const double theta_p = in.theta_p, rep_g = in.rep_g, rep_rho = in.rep_rho;
    const double w0 = in.w0;
    const std::size_t un = static_cast<std::size_t>(n), ud = static_cast<std::size_t>(d);
    const std::size_t ut = static_cast<std::size_t>(n_tiers);

    double* q = out.q;
    std::fill_n(q, d, 0.0);
    std::int8_t* status = out.status;                 // 0 not hit, 1 filled, 2 rejected at last look, 3 absent (reputation)
    std::fill_n(status, n, std::int8_t{0});
    double* delta = out.delta;
    std::fill_n(delta, n, 0.0);
    std::vector<double> price(un, 0.0);
    std::vector<double> ref(un, 0.0);
    i64* exec_row = out.exec_row;
    std::fill_n(exec_row, n, i64{-1});
    double* pnl = out.pnl;                            // spread P&L of fills; for rejects, what the fill would have made
    std::fill_n(pnl, n, 0.0);
    std::vector<i64> pend(un, 0);
    i64 head = 0, tail = 0;
    double acc[4] = {0.0, 0.0, 0.0, 0.0};             // hedge half-spread, temporary (eta) cost, hedge volume, book-walking cost
    double inv_acc = 0.0;
    double spread = 0.0;
    std::vector<double> tra(ud, 0.0);                 // transient displacement, bp
    std::vector<double> per(ud, 0.0);                 // permanent displacement, bp
    const i64 hist_rows = in.lat + 1;
    std::vector<double> hist(static_cast<std::size_t>(hist_rows) * ud, 0.0);   // displacement at the end of recent rows
    std::vector<double> rep(ut, 0.0);
    const i64 n_snap = snapshot_count(n_rows, in.snap_every);
    double* snap_q = out.snap_q;
    double* snap_pnl = out.snap_pnl;
    std::fill_n(snap_q, n_snap * d, 0.0);
    std::fill_n(snap_pnl, n_snap * 4, 0.0);
    const double dt_h = static_cast<double>(in.hedge_every) * in.step_s;
    const double decay = std::exp(-in.rho_t * in.step_s);
    std::vector<double> vh(ud, 0.0);
    std::vector<double> disp(ud, 0.0);
    std::vector<double> disp_ref(ud, 0.0);
    const std::size_t nc = static_cast<std::size_t>(in.n_clients);
    std::vector<double> cs(nc, 0.0);                  // per client: sum of z x normalised markout, and sum of z
    std::vector<double> cw(nc, 0.0);
    std::vector<i64> mq(un, 0);                       // fills waiting for their markout
    std::vector<double> mq_m(un, 0.0);
    i64 mh = 0, mt = 0;
    std::vector<double> exc(ut, 0.0);                 // Hawkes excitation per tier (sum of decayed request marks)
    std::vector<double> wr(in.wr_init, in.wr_init + n_tiers);   // win-ratio score per tier
    std::vector<double> hk_fade(ut, 0.0), lam_bar(ut, 0.0);
    // Hawkes-memory quoting rebinds a and b to local copies of the first grid point, which each row overwrites in place
    const double* a = in.a;
    const double* b = in.b;
    std::vector<double> a_loc, b_loc;
    if (hk_on) {
        for (i64 t = 0; t < n_tiers; ++t) {
            hk_fade[t] = std::exp(-in.hk_decay[t] * in.step_s);
            lam_bar[t] = in.hk_mu0[t] / np_maximum(1.0 - in.hk_branch[t], 1e-12);     // ufunc division: unchecked
        }
        a_loc.assign(in.a_grid, in.a_grid + d * d);
        b_loc.assign(in.b_grid, in.b_grid + d);
        a = a_loc.data();
        b = b_loc.data();
    } else if (in.sig_on) {                           // numba: b = b.copy(); the caller's array stays as passed
        b_loc.assign(in.b, in.b + d);
        b = b_loc.data();
    }
    if (ab_rows > 0) {                                // numba: a = ab_a[0].copy(); b = ab_b[0].copy() (after the above)
        a_loc.assign(in.ab_a, in.ab_a + d * d);
        b_loc.assign(in.ab_b, in.ab_b + d);
        a = a_loc.data();
        b = b_loc.data();
    }
    if (ro_on) {                                      // numba: a = a.copy(); b = b.copy(), scaled in place each row
        a_loc.assign(a, a + d * d);
        b_loc.assign(b, b + d);
        a = a_loc.data();
        b = b_loc.data();
    }
    const std::vector<double> b_sig(b, b + d);
    // the risk layer: the unscaled rule, the volatility EWMA (from the calibrated variance a row) and the drawdown state
    const std::vector<double> ro_a0(a, a + d * d);
    const std::vector<double> ro_b0(b, b + d);
    std::vector<double> ro_v;
    if (ro_on) ro_v.assign(in.ro_var, in.ro_var + d);
    double ro_svol = 1.0, ro_peak = 0.0, ro_last = 1.0;
    bool ro_trip = false;
    std::vector<double> vr_eps(ut, 0.0);              // Volterra-Riccati: each tier's intensity ratio deviation
    std::vector<double> sig_adj(ud, 0.0);             // the signal's adjustment of B at the start of the row
    std::vector<double> nv_amt(ud, 0.0);              // F6: the amount each currency's tabulated speed hedges at a hedge row
    std::vector<double> lq_c(ud, 0.0);                // the impact-aware rule: the hedge objective's linear term
    // numba: tol_use = tol.copy() if ll_opt else tol; the last-look optimum sets a request's tolerance in the copy
    const double* tol_use = in.tol;
    std::vector<double> tol_loc;
    if (ll_opt) {
        tol_loc.assign(in.tol, in.tol + n);
        tol_use = tol_loc.data();
    }
    std::vector<double> sig(ud, 0.0);                 // M9b: expected moves still to come from the desk's own fills, bp
    const double sig_fade = in.sig_on ? std::exp(div(-in.step_s, in.sig_h)) : 1.0;
    // numba: side = side.copy() when a tier reads (rd_rho.max() > 0); readers move requests in the copy
    const i64* side = in.side;
    std::vector<i64> side_loc;
    bool any_reader = false;
    for (i64 t = 0; t < n_tiers; ++t)
        if (in.rd_rho[t] > 0.0) any_reader = true;
    if (any_reader) {
        side_loc.assign(in.side, in.side + n);
        side = side_loc.data();
    }
    std::vector<double> br_s(ud, 0.0);                // F9, F7: each currency's filtered signal
    std::vector<double> br_fade(ud, 0.0);
    std::vector<double> br_add(ud, 0.0);              // the drift's part of the filter over one row
    if (br_on) {
        for (i64 i = 0; i < d; ++i) br_fade[i] = std::exp(-in.br_decay[i] * in.step_s);
        for (i64 i = 0; i < d; ++i)
            br_add[i] = in.br_gain[i] * in.br_drift[i] *
                        (in.br_decay[i] == 0.0 ? in.step_s : div(1.0 - br_fade[i], in.br_decay[i]));
    }
    const i64 n_br = in.br_n;
    // F11: arrival times of each channel's last L requests (s, -inf where absent) kept as a ring per channel
    std::vector<double> rl_times(static_cast<std::size_t>(RL_C * RL_L), -std::numeric_limits<double>::infinity());
    std::vector<i64> rl_head(static_cast<std::size_t>(RL_C), 0);
    std::vector<double> rl_x(static_cast<std::size_t>(RL_C * RL_L), 0.0);
    std::vector<double> rl_s(static_cast<std::size_t>(RL_N_SCALAR), 0.0);
    std::vector<double> rl_a(2, 0.0);
    const double rl_std = rl_on ? std::exp(in.rl_par[RL_LOG_STD_IDX]) : 0.0;
    double rl_risk = 0.0;                             // F11: the integral of q' rl_sigma q dt so far
    i64 ev = 0;
    // numba: g % hedge_every, g // hedge_every, g % snap_every, g // snap_every, g % (lat + 1), and with a schedule
    // g // ab_rows and g - (g // ab_rows) ab_rows: kept by counting
    i64 hedge_phase = 0, hedge_index = 0, snap_phase = 0, snap_index = 0, hist_w = 0, ab_phase = 0, ab_index = 0;

    for (i64 g = 0; g < n_rows; ++g) {
        if (ab_rows > 0) {
            // F1: the coefficients of this row, linear between the two slots around it (before the memory's, which
            // overwrite them whole: with hk_on the schedule has no effect)
            i64 js = ab_index;                        // g // ab_rows
            double fs = static_cast<double>(ab_phase) / static_cast<double>(ab_rows);   // (g - js ab_rows) / ab_rows
            i64 js1 = js + 1 < n_slots ? js + 1 : js;
            if (js >= n_slots) {
                js = n_slots - 1;
                js1 = n_slots - 1;
                fs = 0.0;
            }
            for (i64 i = 0; i < d; ++i) {
                b_loc[i] = in.ab_b[js * d + i] + fs * (in.ab_b[js1 * d + i] - in.ab_b[js * d + i]);
                for (i64 j = 0; j < d; ++j)
                    a_loc[i * d + j] = in.ab_a[(js * d + i) * d + j] +
                                       fs * (in.ab_a[(js1 * d + i) * d + j] - in.ab_a[(js * d + i) * d + j]);
            }
        }
        if (hk_on && vr_on != 0) {
            // Volterra-Riccati: the coefficients from the memory so far, in place of the grid (whose first point,
            // a_grid[0] and b_grid[0], is the base the responses are added to)
            for (i64 t = 0; t < n_tiers; ++t) exc[t] *= hk_fade[t];
            vr_set(a_loc.data(), b_loc.data(), exc.data(), in.hk_mu0, in.hk_branch, in.hk_decay, lam_bar.data(),
                   in.a_grid, in.b_grid, in.vr_w, in.vr_v, in.vr_w2, in.vr_v2, vr_eps.data(), n_tiers, d);
        } else if (hk_on) {
            double xm = 0.0;
            for (i64 t = 0; t < n_tiers; ++t) {
                exc[t] *= hk_fade[t];
                if (in.hk_weight[t] != 0.0 && lam_bar[t] > 0.0) {
                    const double lam_t = in.hk_mu0[t] + in.hk_branch[t] * in.hk_decay[t] * exc[t];
                    xm += in.hk_weight[t] * (div(lam_t, lam_bar[t]) - 1.0);
                }
            }
            const i64 ng = in.n_grid;
            const double* x_grid = in.x_grid;
            i64 jg;
            double fr;
            if (xm <= x_grid[0]) {
                jg = 0;
                fr = 0.0;
            } else if (xm >= x_grid[ng - 1]) {
                jg = ng - 2;
                fr = 1.0;
            } else {
                jg = 0;
                while (x_grid[jg + 1] < xm) ++jg;
                fr = div(xm - x_grid[jg], x_grid[jg + 1] - x_grid[jg]);
            }
            for (i64 i = 0; i < d; ++i) {
                b_loc[i] = in.b_grid[jg * d + i] + fr * (in.b_grid[(jg + 1) * d + i] - in.b_grid[jg * d + i]);
                for (i64 j = 0; j < d; ++j)
                    a_loc[i * d + j] = in.a_grid[(jg * d + i) * d + j] +
                                       fr * (in.a_grid[((jg + 1) * d + i) * d + j] - in.a_grid[(jg * d + i) * d + j]);
            }
        }
        if (in.sig_on) {
            for (i64 i = 0; i < d; ++i) sig[i] *= sig_fade;
            for (i64 i = 0; i < d; ++i) {
                double adj = 0.0;
                for (i64 j = 0; j < d; ++j) adj += in.sig_k[i * d + j] * sig[j];
                sig_adj[i] = adj;
                b_loc[i] = (hk_on || ab_rows > 0 ? b_loc[i] : b_sig[i]) - div(adj, in.sig_h);
            }
        }
        if (g > 0) {
            for (i64 i = 0; i < d; ++i) {
                const double old = tra[i] + per[i];
                tra[i] *= decay;
                const double ratio = div(div(value[g * d + i], value[(g - 1) * d + i]) * (1.0 + (tra[i] + per[i]) * 1e-4),
                                         1.0 + old * 1e-4);
                inv_acc += q[i] * (ratio - 1.0) * 1e4;
                q[i] *= ratio;
            }
        }
        if (br_on && g > 0) {                             // F9, F7: the filter over one row
            for (i64 i = 0; i < d; ++i) br_s[i] = br_s[i] * br_fade[i] + br_add[i];
        }
        for (i64 i = 0; i < d; ++i) disp[i] = tra[i] + per[i];
        if (ro_on) {
            // the risk layer: s = s_vol s_dd ev[g], A = s A0 and B = B0 + (s - 1) b_A whenever s changes
            if (g > 0) {
                double tot = 0.0;
                for (i64 i = 0; i < d; ++i) {
                    const double r_i = (div(value[g * d + i], value[(g - 1) * d + i]) - 1.0) * 1e4;
                    ro_v[i] = in.ro_keep * ro_v[i] + (1.0 - in.ro_keep) * r_i * r_i;
                    tot += div(ro_v[i], in.ro_var[i]);
                }
                ro_svol = nb_min(nb_max(std::sqrt(div(tot, static_cast<double>(d))), 1.0), in.ro_vcap);
            }
            const double cum = spread + inv_acc - acc[0] - (acc[1] + acc[3]);
            if (cum > ro_peak) ro_peak = cum;
            if (in.ro_dd > 0.0 && ro_peak - cum > in.ro_dd) ro_trip = true;
            const double s_ro = ro_svol * (ro_trip ? in.ro_dmult : 1.0) * in.ro_ev[g];
            if (s_ro != ro_last) {
                for (i64 i = 0; i < d; ++i) {
                    b_loc[i] = ro_b0[i] + (s_ro - 1.0) * in.ro_ba[i];
                    for (i64 j = 0; j < d; ++j) a_loc[i * d + j] = s_ro * ro_a0[i * d + j];
                }
                ro_last = s_ro;
            }
        }
        while (mh < mt && exec_row[mq[mh]] + in.as_rows <= g) {
            const i64 k = mq[mh];
            const i64 pr = in.pair[k];
            const double m_now = mid2(value, d, g, in.pair_base[pr], in.pair_quote[pr], disp.data());
            const double xn = div(static_cast<double>(side[k]) * (div(m_now, mq_m[mh]) - 1.0) * 1e4,
                                  in.pair_vol[pr] * in.as_sqrt);
            cs[in.client[k]] += in.z[k] * xn;
            cw[in.client[k]] += in.z[k];
            ++mh;
        }
        while (head < tail && exec_row[pend[head]] <= g) {
            const i64 k = pend[head];
            ++head;
            const i64 bi = in.pair_base[in.pair[k]], qi = in.pair_quote[in.pair[k]];
            const double m = mid2(value, d, g, bi, qi, disp.data());
            const i64 s = side[k];
            const double sd = static_cast<double>(s);
            const double y = static_cast<double>(-s) * (div(m, ref[k]) - 1.0) * 1e4;   // the move in the desk's favour, bp
            bool accepted = true;
            if (ll_mode == 1) {
                accepted = std::fabs(y) <= tol_use[k];
            } else if (ll_mode == 2) {
                if (y < -tol_use[k]) {
                    accepted = false;
                } else if (y > tol_use[k]) {
                    price[k] = price[k] * (1.0 - sd * (y - tol_use[k]) * 1e-4);       // pass the move beyond tol to the client
                }
            }
            if (rep_g != 0.0) rep[in.tier[k]] = (1.0 - rep_rho) * rep[in.tier[k]] + rep_rho * (accepted ? 0.0 : 1.0);
            if (!accepted) {
                status[k] = 2;
                pnl[k] = sd * (div(price[k], m) - 1.0) * 1e4 * in.z[k];
            } else {
                status[k] = 1;
                if (bi >= 0) q[bi] -= sd * in.z[k];
                if (qi >= 0) q[qi] += div(sd * in.z[k] * price[k], m);
                pnl[k] = sd * (div(price[k], m) - 1.0) * 1e4 * in.z[k];
                spread += pnl[k];
                if (br_on)
                    filter_fill(br_s.data(), in.br_gain, in.br_w[in.tier[k]], bi, qi, static_cast<double>(-s) * in.z[k],
                                div(sd * in.z[k] * price[k], m));
                if (in.sig_on) signal(sig.data(), bi, qi, sd, in.mu[k]);
                if (learn) {
                    mq[mt] = k;
                    mq_m[mt] = m;
                    ++mt;
                }
                bool gate = false;
                if (ext_gate && mode != 2) {
                    const double cost = (bi >= 0 ? psi[g * d + bi] : 0.0) + (qi >= 0 ? psi[g * d + qi] : 0.0);
                    gate = client_mu(in.client[k], in.pair[k], cs.data(), cw.data(), in.k_prior, w0, in.pair_vol,
                                     in.as_sqrt) > cost;
                }
                if (mode == 2 || gate) {
                    for (i64 i = 0; i < d; ++i) disp[i] = tra[i] + per[i];
                    if (bi >= 0)
                        hedge2(q, bi, sd * in.z[k], psi[g * d + bi], eta[bi], kappa[bi], theta_p, dt_h, acc, tra.data(),
                               per.data(), inv_acc);
                    // numba: -s * z * price / m with s an int64, so the negation happens in integers before the product
                    if (qi >= 0)
                        hedge2(q, qi, div(static_cast<double>(-s) * in.z[k] * price[k], m), psi[g * d + qi], eta[qi],
                               kappa[qi], theta_p, dt_h, acc, tra.data(), per.data(), inv_acc);
                    for (i64 i = 0; i < d; ++i) disp[i] = tra[i] + per[i];
                }
            }
        }
        // max(g - lat, 0) with numba's max: the second argument wins only if it is strictly greater
        const i64 g_lat = g - in.lat;
        const i64 gr = (0 > g_lat) ? 0 : g_lat;
        if (g_lat >= 0) {
            const i64 slot = (hist_w + 1 == hist_rows) ? 0 : hist_w + 1;        // (g - lat) % (lat + 1)
            for (i64 i = 0; i < d; ++i) disp_ref[i] = hist[slot * d + i];
        } else {
            for (i64 i = 0; i < d; ++i) disp_ref[i] = 0.0;
        }
        while (ev < n && in.row[ev] == g) {
            const i64 k = ev;
            ++ev;
            double gate = 1.0;
            if (rep_g != 0.0) gate = std::exp(-rep_g * rep[in.tier[k]]);
            if (in.wr_alpha[in.tier[k]] > 0.0) {
                const i64 t_k = in.tier[k];
                gate *= in.wr_gmin[t_k] +
                        div(1.0 - in.wr_gmin[t_k], 1.0 + std::exp(-in.wr_ups[t_k] * (wr[t_k] - in.wr_r0[t_k])));
            }
            if (gate < 1.0 && in.u_rep[k] >= gate) {
                status[k] = 3;
                continue;
            }
            if (hk_on) {
                exc[in.tier[k]] += 1.0;
                if (vr_on == 2) {                         // state feedback: from the memory that includes this request
                    vr_set(a_loc.data(), b_loc.data(), exc.data(), in.hk_mu0, in.hk_branch, in.hk_decay, lam_bar.data(),
                           in.a_grid, in.b_grid, in.vr_w, in.vr_v, in.vr_w2, in.vr_v2, vr_eps.data(), n_tiers, d);
                    if (in.sig_on)
                        for (i64 i = 0; i < d; ++i) b_loc[i] -= div(sig_adj[i], in.sig_h);
                }
            }
            const i64 bi = in.pair_base[in.pair[k]], qi = in.pair_quote[in.pair[k]];
            if (skew && in.rd_rho[in.tier[k]] > 0.0 && !in.flat[in.tier[k]]) {
                double aqd = 0.0;
                if (bi >= 0)
                    for (i64 j = 0; j < d; ++j) aqd -= a[bi * d + j] * q[j];
                if (qi >= 0)
                    for (i64 j = 0; j < d; ++j) aqd += a[qi * d + j] * q[j];
                if (static_cast<double>(side[k]) * aqd < 0.0 &&
                    in.u_flip[k] < div(in.rd_rho[in.tier[k]] * 2.0 * std::fabs(aqd), in.rd_sref))
                    side_loc[k] = -side_loc[k];       // a reader takes the side the shown skew says will hurt the desk
            }
            const i64 s = side[k];
            const double sd = static_cast<double>(s);
            const double zz = in.z[k];
            double p = 0.0;
            if (skew && nv_on) {
                // F6: the shadow price of the request, the fall in the value tables over the request's legs per unit of
                // size, at the inventory with the leg's change applied and the transient displacement; the slope continues
                // beyond the inventory grid. (No transient-impact terms, no flat ladders: only the tables.)
                if (bi >= 0)
                    p += div(tab(in.nv_v, in.nv_v_nq, in.nv_v_nx, bi, q[bi], tra[bi], in.nv_q0, in.nv_dq, in.nv_x0[bi],
                                 in.nv_dx[bi], in.nv_nx[bi], true) -
                                 tab(in.nv_v, in.nv_v_nq, in.nv_v_nx, bi, q[bi] - sd * zz, tra[bi], in.nv_q0, in.nv_dq,
                                     in.nv_x0[bi], in.nv_dx[bi], in.nv_nx[bi], true),
                             zz);
                if (qi >= 0)
                    p += div(tab(in.nv_v, in.nv_v_nq, in.nv_v_nx, qi, q[qi], tra[qi], in.nv_q0, in.nv_dq, in.nv_x0[qi],
                                 in.nv_dx[qi], in.nv_nx[qi], true) -
                                 tab(in.nv_v, in.nv_v_nq, in.nv_v_nx, qi, q[qi] + sd * zz, tra[qi], in.nv_q0, in.nv_dq,
                                     in.nv_x0[qi], in.nv_dx[qi], in.nv_nx[qi], true),
                             zz);
            } else if (skew) {
                double vaq = 0.0, vav = 0.0, vb = 0.0;
                if (bi >= 0) {
                    double aq = 0.0;
                    for (i64 j = 0; j < d; ++j) aq += a[bi * d + j] * q[j];
                    vaq -= sd * zz * aq;
                    vb -= sd * zz * b[bi];
                    vav += zz * zz * a[bi * d + bi];
                }
                if (qi >= 0) {
                    double aq = 0.0;
                    for (i64 j = 0; j < d; ++j) aq += a[qi * d + j] * q[j];
                    vaq += sd * zz * aq;
                    vb += sd * zz * b[qi];
                    vav += zz * zz * a[qi * d + qi];
                }
                if (bi >= 0 && qi >= 0) vav -= 2.0 * zz * zz * a[bi * d + qi];
                if (in.flat[in.tier[k]]) vaq = 0.0;      // zero-inventory pricing for this tier
                p = div(2.0 * vaq + vav + vb, zz);
                if (bi >= 0) p -= sd * b0[bi] * tra[bi];
                if (qi >= 0) p += sd * b0[qi] * tra[qi];
                if (lq_on) {
                    // the impact-aware rule: each leg's displacement term (lq_qx tra) of its currency
                    if (bi >= 0) {
                        double w_x = 0.0;
                        for (i64 j = 0; j < d; ++j) w_x += in.lq_qx[bi * d + j] * tra[j];
                        p -= sd * w_x;
                    }
                    if (qi >= 0) {
                        double w_x = 0.0;
                        for (i64 j = 0; j < d; ++j) w_x += in.lq_qx[qi * d + j] * tra[j];
                        p += sd * w_x;
                    }
                }
            }
            if (rl_on) {
                // F11: the network's two residuals of this request's quote, from the request's state and the arrivals so far
                const double* eps_k = in.rl_eps + 2 * k;
                rl_act(g, n_rows, in.step_s, s, zz, in.tier[k], p, in.mu[k], in.rl_pscale[k], q, d, in.rl_sigma, in.rl_par,
                       rl_std, eps_k, rl_times.data(), rl_x.data(), rl_s.data(), rl_a.data());
                if (in.rl_log) {
                    std::copy(rl_x.begin(), rl_x.end(), in.rl_gaps + k * (RL_C * RL_L));
                    std::copy(rl_s.begin(), rl_s.end(), in.rl_sc + k * RL_N_SCALAR);
                    in.rl_act[2 * k] = rl_a[0];
                    in.rl_act[2 * k + 1] = rl_a[1];
                    in.rl_cum[2 * k] = spread + inv_acc - acc[0] - (acc[1] + acc[3]);
                    in.rl_cum[2 * k + 1] = rl_risk;
                    in.rl_dec[k] = true;
                }
                p = p * std::exp(nb_min(nb_max(rl_a[1], -RL_LOG_SKEW_MAX), RL_LOG_SKEW_MAX)) +
                    nb_min(nb_max(rl_a[0], -RL_OFFSET_MAX), RL_OFFSET_MAX) * in.rl_pscale[k];
                const i64 ch = 2 * in.tier[k] + (s > 0 ? 0 : 1);
                if (ch < RL_C) {
                    rl_times[static_cast<std::size_t>(ch * RL_L + rl_head[ch])] = static_cast<double>(g) * in.step_s;
                    rl_head[ch] = (rl_head[ch] + 1) % RL_L;
                }
            }
            double x = p + (learn ? client_mu(in.client[k], in.pair[k], cs.data(), cw.data(), in.k_prior, w0,
                                              in.pair_vol, in.as_sqrt)
                                  : in.mu[k]);
            if (in.hr_kappa[in.tier[k]] != 0.0) x -= in.hr_kappa[in.tier[k]] * (in.hr_target[in.tier[k]] - wr[in.tier[k]]);
            double dl;
            if (ll_opt && in.ll[k] && ll_mode == 2) {
                // F5: the quote and the tolerance of a last-look request from the joint optimum at its shadow price plus the
                // reputation term (W(R) - W(R_acc)) / z, with J = W(R_rej) - W(R); the prior weight w0 is left alone
                const double r_t = rep[in.tier[k]];
                const double* w_t = in.ll_w + in.tier[k] * in.ll_n_r;
                const double w_r = ll_interp_r(w_t, in.ll_n_r, r_t);
                const double wa = ll_interp_r(w_t, in.ll_n_r, (1.0 - rep_rho) * r_t);
                const double wj = ll_interp_r(w_t, in.ll_n_r, (1.0 - rep_rho) * r_t + rep_rho);
                double tol_star, value_star;
                dl = ll_best_quote(in.alpha_d[k], in.beta_d[k], x + div(w_r - wa, zz), wj - w_r, zz, in.ll_m[k], in.ll_nu[k],
                                   tol_star, value_star);
                tol_loc[k] = tol_star;
            } else {
                dl = x + div(1.0 + w_exp(-(1.0 + in.alpha_d[k] + in.beta_d[k] * x)), in.beta_d[k]);
            }
            const double r = mid2(value, d, gr, bi, qi, disp_ref.data());
            if (ref_on)
                price[k] = r * (1.0 + in.ref_shift[k] * 1e-4) * (1.0 + sd * dl * 1e-4);
            else
                price[k] = r * (1.0 + sd * dl * 1e-4);
            ref[k] = r;
            delta[k] = dl;
            const double d_eff = sd * (div(price[k], mid2(value, d, g, bi, qi, disp.data())) - 1.0) * 1e4;
            const bool hit = in.u[k] < div(1.0, 1.0 + std::exp(in.alpha_t[k] + in.beta_t[k] * d_eff));
            if (in.wr_alpha[in.tier[k]] > 0.0)
                wr[in.tier[k]] = (1.0 - in.wr_alpha[in.tier[k]]) * wr[in.tier[k]] + in.wr_alpha[in.tier[k]] * (hit ? 1.0 : 0.0);
            if (hit) {
                if (in.ll[k]) {
                    exec_row[k] = g + in.hold;
                    pend[tail] = k;
                    ++tail;
                } else {
                    exec_row[k] = g;
                    status[k] = 1;
                    const double m = mid2(value, d, g, bi, qi, disp.data());
                    if (bi >= 0) q[bi] -= sd * zz;
                    if (qi >= 0) q[qi] += div(sd * zz * price[k], m);
                    pnl[k] = sd * (div(price[k], m) - 1.0) * 1e4 * zz;
                    spread += pnl[k];
                    if (br_on)
                        filter_fill(br_s.data(), in.br_gain, in.br_w[in.tier[k]], bi, qi, static_cast<double>(-s) * zz,
                                    div(sd * zz * price[k], m));
                    if (in.sig_on) signal(sig.data(), bi, qi, sd, in.mu[k]);
                    if (learn) {
                        mq[mt] = k;
                        mq_m[mt] = m;
                        ++mt;
                    }
                    bool gate_hedge = false;
                    if (ext_gate && mode != 2) {
                        const double cost = (bi >= 0 ? psi[g * d + bi] : 0.0) + (qi >= 0 ? psi[g * d + qi] : 0.0);
                        gate_hedge = client_mu(in.client[k], in.pair[k], cs.data(), cw.data(), in.k_prior, w0,
                                               in.pair_vol, in.as_sqrt) > cost;
                    }
                    if (mode == 2 || gate_hedge) {
                        if (bi >= 0)
                            hedge2(q, bi, sd * zz, psi[g * d + bi], eta[bi], kappa[bi], theta_p, dt_h, acc, tra.data(),
                                   per.data(), inv_acc);
                        if (qi >= 0)
                            hedge2(q, qi, div(static_cast<double>(-s) * zz * price[k], m), psi[g * d + qi], eta[qi],
                                   kappa[qi], theta_p, dt_h, acc, tra.data(), per.data(), inv_acc);
                        for (i64 i = 0; i < d; ++i) disp[i] = tra[i] + per[i];
                    }
                }
            }
        }
        if (hedge_phase == 0) {                           // g % hedge_every == 0
            if (br_on && mode == 0) {
                // F9, F7: each currency trades (c_S S + c_q q + c_0) times the hedge interval, row min(j, last) of the tables
                const i64 jb = nb_min(hedge_index, n_br - 1);
                for (i64 i = 0; i < d; ++i) {
                    const double br_amt =
                        (in.br_cs[jb * d + i] * br_s[i] + in.br_cq[jb * d + i] * q[i] + in.br_c0[jb * d + i]) * dt_h;
                    if (br_amt != 0.0)
                        hedge2(q, i, br_amt, psi[g * d + i], eta[i], kappa[i], theta_p, dt_h, acc, tra.data(), per.data(),
                               inv_acc);
                }
            } else if (nv_on && mode == 0) {
                // F6: each currency trades its tabulated speed times the hedge interval; all the amounts are computed
                // first (from the inventory and displacement before any of them trades), then executed
                for (i64 i = 0; i < d; ++i)
                    nv_amt[i] = tab(in.nv_u, in.nv_u_nq, in.nv_u_nx, i, q[i], tra[i], in.nv_q0, in.nv_dq, in.nv_x0[i],
                                    in.nv_dx[i], in.nv_nx[i], false) *
                                dt_h;
                for (i64 i = 0; i < d; ++i)
                    if (nv_amt[i] != 0.0)
                        hedge2(q, i, nv_amt[i], psi[g * d + i], eta[i], kappa[i], theta_p, dt_h, acc, tra.data(),
                               per.data(), inv_acc);
            } else if (lq_on && mode == 0) {
                // the impact-aware rule: v maximises c'v - v'H v - sum psi |v|, c = lq_cq q + lq_cx tra + lq_c0 and H =
                // lq_h, by coordinate descent with mode 0's sweeps and stopping rule
                for (i64 i = 0; i < d; ++i) {
                    double c = in.lq_c0[i];
                    for (i64 j = 0; j < d; ++j) c += in.lq_cq[i * d + j] * q[j];
                    for (i64 j = 0; j < d; ++j) c += in.lq_cx[i * d + j] * tra[j];
                    lq_c[i] = c;
                    vh[i] = 0.0;
                }
                for (int sweep = 0; sweep < 50; ++sweep) {
                    double change = 0.0;
                    for (i64 i = 0; i < d; ++i) {
                        double c = lq_c[i];
                        for (i64 j = 0; j < d; ++j)
                            if (j != i) c -= 2.0 * in.lq_h[i * d + j] * vh[j];
                        const double x = std::fabs(c) - psi[g * d + i];
                        const double nw = x > 0.0 ? div(np_sign(c) * x, 2.0 * in.lq_h[i * d + i]) : 0.0;
                        const double moved = std::fabs(nw - vh[i]);
                        if (moved > change) change = moved;      // max(change, moved): the second wins only if greater
                        vh[i] = nw;
                    }
                    if (change < 1e-10) break;
                }
                for (i64 i = 0; i < d; ++i)
                    if (vh[i] != 0.0)
                        hedge2(q, i, vh[i], psi[g * d + i], eta[i], kappa[i], theta_p, dt_h, acc, tra.data(), per.data(),
                               inv_acc);
            } else if (mode == 0) {
                // the hedge v maximises theta(q + v) - sum psi |v| - sum eta v^2 / dt (coordinate descent, convex), with
                // the transient-impact terms b0 tra and keff q in the signal and kappa / 2 in the curvature
                for (i64 i = 0; i < d; ++i) vh[i] = 0.0;
                for (int sweep = 0; sweep < 50; ++sweep) {
                    double change = 0.0;
                    for (i64 i = 0; i < d; ++i) {
                        double c = 0.5 * b[i] - a[i * d + i] * vh[i] + 0.5 * b0[i] * tra[i] - 0.5 * keff[i] * q[i];
                        for (i64 j = 0; j < d; ++j) c += a[i * d + j] * (q[j] + vh[j]);
                        const double x = std::fabs(c) - 0.5 * psi[g * d + i];
                        const double nw =
                            x > 0.0 ? div(-np_sign(c) * x, a[i * d + i] + div(eta[i], dt_h) + 0.5 * kappa[i]) : 0.0;
                        const double moved = std::fabs(nw - vh[i]);
                        if (moved > change) change = moved;      // max(change, moved): the second wins only if greater
                        vh[i] = nw;
                    }
                    if (change < 1e-10) break;
                }
                if (ro_on) {                              // the risk layer's caps: a hedge is cut back to leave the cap
                    for (i64 i = 0; i < d; ++i) {
                        if (in.ro_cap[i] > 0.0) {
                            const double t_i = q[i] + vh[i];
                            if (t_i > in.ro_cap[i])
                                vh[i] = in.ro_cap[i] - q[i];
                            else if (t_i < -in.ro_cap[i])
                                vh[i] = -in.ro_cap[i] - q[i];
                        }
                    }
                }
                for (i64 i = 0; i < d; ++i)
                    if (vh[i] != 0.0)
                        hedge2(q, i, vh[i], psi[g * d + i], eta[i], kappa[i], theta_p, dt_h, acc, tra.data(), per.data(),
                               inv_acc);
            } else if (mode == 1) {
                for (i64 i = 0; i < d; ++i)
                    if (std::fabs(q[i]) > in.limit)
                        hedge2(q, i, -q[i], psi[g * d + i], eta[i], kappa[i], theta_p, dt_h, acc, tra.data(), per.data(),
                               inv_acc);
            } else if (mode == 3) {
                const i64 j = hedge_index;                    // g // hedge_every
                if (j < in.sched_rows) {
                    for (i64 i = 0; i < d; ++i)
                        if (in.sched[j * in.sched_cols + i] != 0.0)
                            hedge2(q, i, in.sched[j * in.sched_cols + i], psi[g * d + i], eta[i], kappa[i], theta_p, dt_h,
                                   acc, tra.data(), per.data(), inv_acc);
                }
            }
        }
        if (rl_on) rl_risk += quad(q, d, in.rl_sigma) * in.step_s;
        for (i64 i = 0; i < d; ++i) hist[hist_w * d + i] = tra[i] + per[i];
        if (snap_phase == 0) {                            // g % snap_every == 0
            const i64 j = snap_index;                     // g // snap_every
            for (i64 i = 0; i < d; ++i) snap_q[j * d + i] = q[i];
            snap_pnl[j * 4 + 0] = spread;
            snap_pnl[j * 4 + 1] = inv_acc;
            snap_pnl[j * 4 + 2] = -acc[0];
            snap_pnl[j * 4 + 3] = -(acc[1] + acc[3]);
        }
        if (++hedge_phase == in.hedge_every) {
            hedge_phase = 0;
            ++hedge_index;
        }
        if (++snap_phase == in.snap_every) {
            snap_phase = 0;
            ++snap_index;
        }
        if (++hist_w == hist_rows) hist_w = 0;
        if (ab_rows > 0 && ++ab_phase == ab_rows) {
            ab_phase = 0;
            ++ab_index;
        }
    }
    if (rl_on) {
        in.rl_end[0] = spread + inv_acc - acc[0] - (acc[1] + acc[3]);
        in.rl_end[1] = rl_risk;
    }
    for (i64 i = 0; i < d; ++i) out.disp_end[i] = tra[i] + per[i];
    out.spread = spread;
    out.inventory = inv_acc;
    out.hedge_spread = acc[0];
    out.hedge_impact = acc[1] + acc[3];
    out.hedge_volume = acc[2];
    out.book_cost = acc[3];
}

}  // namespace g10
