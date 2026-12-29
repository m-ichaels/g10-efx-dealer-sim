import numpy as np
import pytest

from g10desk import hsn
from g10desk.market import PAIR_BASE, PAIR_QUOTE
from g10desk.sim import run
from g10desk.sim2 import run2
from g10desk.universe import PAIRS

D = 9
EUR = 0
EURUSD, USDCHF = PAIRS.index("EURUSD"), PAIRS.index("USDCHF")


def market(n=2_000, vol=0.0, seed=0):
    rng = np.random.default_rng(seed)
    value = np.exp(np.cumsum(rng.normal(0, vol * 1e-4, (n, D)), axis=0)) * np.linspace(0.5, 1.5, D)
    return value, np.full((n, D), 0.05)


def args(value, psi, req, a, b, mode, ll, tol, alpha, beta, eta, limit=1e9, lat=1, hold=1):
    n = req["row"].size
    full = lambda x: np.full(n, x, float)
    return (value, psi, req["row"], req["pair"], req["side"], req["z"], req["u"], full(alpha), full(beta), full(alpha),
            full(beta), full(0.1), np.full(n, ll), full(tol), PAIR_BASE, PAIR_QUOTE, a, b, np.full(D, eta), True, mode,
            limit, 10, lat, hold, 0.1, 100)


def requests(n, seed, n_rows=1_900):
    rng = np.random.default_rng(seed)
    return dict(row=np.sort(rng.integers(0, n_rows, n)).astype(np.int64), pair=rng.integers(0, len(PAIRS), n),
                side=rng.choice([-1, 1], n).astype(np.int64), z=rng.choice([1.0, 5.0, 20.0], n), u=rng.uniform(size=n))


def extra(n, kappa=0.0, rho_t=0.1, theta=0.0, ll_mode=1, rep_rho=0.0, rep_g=0.0, sched=None):
    return (np.zeros(n), np.zeros(n, np.int64), np.full(D, kappa), rho_t, theta, ll_mode, rep_rho, rep_g, 6,
            np.zeros((1, D)) if sched is None else sched, np.zeros(D), np.zeros(D),
            np.zeros(n, np.int64), np.zeros(1), 1.0, np.ones(len(PAIRS)), 600, np.sqrt(60.0), False, False,
            False, np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6), np.zeros((2, D, D)), np.zeros((2, D)),
            np.array([0.0, 1.0]), np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6),
            np.zeros(6), False, 60.0, np.zeros((D, D)), np.ones(n), np.zeros(6), 1.0, np.zeros(6, np.bool_),
            0, np.zeros((6, D, D)), np.zeros((6, D)), np.zeros((6, 6, D, D)), np.zeros((6, 6, D)),
            0, np.zeros((1, D, D)), np.zeros((1, D)),
            False, np.zeros((D, 2, 1)), np.zeros((D, 2, 1)), 0.0, 1.0, np.zeros(D), np.ones(D), np.ones(D, np.int64),
            False, np.zeros((6, 2)), np.zeros(n), np.ones(n),
            False, np.zeros((1, D)), np.zeros((1, D)), np.zeros((1, D)), np.zeros(D), np.zeros(D), np.zeros(D),
            np.zeros(6),
            False, np.zeros(hsn.n_params()), np.zeros((1, 2)), np.zeros((D, D)), np.zeros(1), False,
            np.zeros((1, hsn.C, hsn.L)), np.zeros((1, hsn.N_SCALAR)), np.zeros((1, 2)), np.zeros((1, 2)),
            np.zeros(1, np.bool_), np.zeros(2),
            False, np.zeros(1),
            False, np.zeros((D, D)), np.zeros((D, D)), np.zeros((D, D)), np.zeros((D, D)), np.zeros(D),
            False, 1.0, np.ones(D), 1.0, 0.0, 1.0, np.ones(1), np.zeros(D), np.zeros(D))


# the names of extra()'s items, in order (run2's arguments from u_rep and tier on, without sim.run's)
EXTRA_NAMES = ("u_rep", "tier", "kappa", "rho_t", "theta_p", "ll_mode", "rep_rho", "rep_g", "n_tiers", "sched", "b0",
               "keff", "client", "k_prior", "w0", "pair_vol", "as_rows", "as_sqrt", "learn", "ext_gate", "hk_on",
               "hk_decay", "hk_branch", "hk_mu0", "hk_weight", "a_grid", "b_grid", "x_grid", "wr_alpha", "wr_gmin",
               "wr_ups", "wr_r0", "wr_init", "hr_kappa", "hr_target", "sig_on", "sig_h", "sig_k", "u_flip", "rd_rho",
               "rd_sref", "flat", "vr_on", "vr_w", "vr_v", "vr_w2", "vr_v2", "ab_rows", "ab_a", "ab_b", "nv_on",
               "nv_v", "nv_u", "nv_q0", "nv_dq", "nv_x0", "nv_dx", "nv_nx", "ll_opt", "ll_w", "ll_m", "ll_nu",
               "br_on", "br_cs", "br_cq", "br_c0", "br_gain", "br_decay", "br_drift", "br_w",
               "rl_on", "rl_par", "rl_eps", "rl_sigma", "rl_pscale", "rl_log", "rl_gaps", "rl_sc", "rl_act", "rl_cum",
               "rl_dec", "rl_end", "ref_on", "ref_shift", "lq_on", "lq_qx", "lq_h", "lq_cq", "lq_cx", "lq_c0",
               "ro_on", "ro_keep", "ro_var", "ro_vcap", "ro_dd", "ro_dmult", "ro_ev", "ro_cap", "ro_ba")


def _set(more, **kw):
    """The extensions `more` with named arguments replaced."""
    assert len(more) == len(EXTRA_NAMES)
    more = list(more)
    for key, val in kw.items():
        more[EXTRA_NAMES.index(key)] = val
    return tuple(more)


def signal_on(more, k=50.0):
    """The extensions `more` with the own-flow signal (M9b) switched on, sig_k = k I."""
    return _set(more, sig_on=True, sig_h=60.0, sig_k=np.eye(D) * k)


def readers_on(more, tier_of, u_flip, rho=0.0, sref=1.0, flat=()):
    """The extensions `more` with request tiers `tier_of`, reader sensitivity rho for tier 1 and flat ladders for
    the tiers in `flat` (M9)."""
    rd_rho, fl = np.zeros(6), np.zeros(6, np.bool_)
    rd_rho[1] = rho
    fl[list(flat)] = True
    return _set(more, tier=np.asarray(tier_of, np.int64), u_flip=np.asarray(u_flip, float), rd_rho=rd_rho,
                rd_sref=sref, flat=fl)


def insert(base, more):
    # run2 takes u_rep and tier after u (position 7), then sim.run's remaining arguments, then the extensions
    return base[:7] + more[:2] + base[7:] + more[2:]


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("ll", [False, True])
def test_neutral_settings_reproduce_run_exactly(mode, ll):
    value, psi = market(vol=0.5, seed=1)
    req = requests(300, 2)
    a = np.eye(D) * 2e-3
    a[0, 5] = a[5, 0] = 1e-3
    base = args(value, psi, req, a, np.full(D, 0.01), mode, ll, 0.4, 0.0, 2.0, 0.1, limit=20.0)
    r1 = run(*base)
    r2 = run2(*insert(base, extra(req["row"].size)))
    for x, y in zip(r1, r2[:12]):
        assert np.array_equal(np.asarray(x), np.asarray(y))


def test_impact_of_one_hedge_cost_displacement_and_decay():
    n_rows = 1_000
    value, psi = market(n=n_rows)
    psi[:] = 0.0
    req = dict(row=np.array([0]), pair=np.array([EURUSD]), side=np.array([-1]), z=np.array([100.0]), u=np.array([0.0]))
    kappa, rho_t, theta = 0.02, 0.05, 0.25
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 1, False, 1e9, -5.0, 1.0, 0.0, limit=50.0, lat=0)
    r = run2(*insert(base, extra(1, kappa=kappa, rho_t=rho_t, theta=theta)))
    assert r[0][0] == 1                                         # the client sold 100m EUR: the desk is long
    assert r[13] == pytest.approx(0.5 * kappa * 100.0 ** 2)      # book-walking cost of flattening at once
    steps = n_rows - 1
    expect = kappa * -100.0 * (theta + (1 - theta) * np.exp(-rho_t * 0.1) ** steps)
    assert r[12][EUR] == pytest.approx(expect, rel=1e-12)
    assert r[7] == pytest.approx(0.0, abs=1e-9)                  # flat after the hedge: no revaluation P&L


def test_twap_cost_matches_the_obizhaeva_wang_closed_form():
    """Liquidating a long position in N equal clips in a flat market loses exactly
    sum_k (kappa v_k^2 / 2 + v_k D_k^-) with D_k^- the displacement left by earlier clips."""
    n_rows, every = 4_000, 10
    value, psi = market(n=n_rows)
    psi[:] = 0.0
    kappa, rho_t, theta = 0.01, 0.2, 0.3
    x, n_clips = 120.0, 12
    sched = np.zeros((n_rows // every + 1, D))
    sched[1:n_clips + 1, EUR] = -x / n_clips                     # one clip a second from t = 1 s
    req = dict(row=np.array([0]), pair=np.array([EURUSD]), side=np.array([-1]), z=np.array([x]), u=np.array([0.0]))
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 3, False, 1e9, -8.0, 1.0, 0.0, lat=0)
    r = run2(*insert(base, extra(1, kappa=kappa, rho_t=rho_t, theta=theta, sched=sched)))
    v = -x / n_clips
    dt = every * 0.1
    cost = 0.0
    for k in range(n_clips):
        d_minus = sum(kappa * v * (theta + (1 - theta) * np.exp(-rho_t * dt * (k - j))) for j in range(k))
        cost += 0.5 * kappa * v * v + v * d_minus
    total = r[6] + r[7] - r[8] - r[9]
    # the closed form is the linearisation of the multiplicative displacement (1 + D 1e-4): agreement to second order
    # (the plan's M1 acceptance asks for 1%)
    assert total - r[6] == pytest.approx(-cost, rel=1e-4)
    assert abs(r[11][EUR]) < 1e-2


def test_fair_last_look_rejects_adverse_moves_and_passes_on_favourable_ones():
    value, psi = market()
    value[200:, EUR] *= 1 + 3e-4                                  # EUR up 3 bp at row 200
    req = dict(row=np.array([199, 199]), pair=np.array([EURUSD, EURUSD]), side=np.array([1, -1]),
               z=np.array([1.0, 1.0]), u=np.array([0.0, 0.0]))
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 1, True, 1.0, 0.0, 5.0, 0.0, lat=0, hold=1)
    r = run2(*insert(base, extra(2, ll_mode=2)))
    assert r[0][0] == 2                                           # client buy, price up 3 bp: adverse, rejected
    assert r[0][1] == 1                                           # client sell, price up: favourable, filled
    # the desk keeps its markup plus tol (1 bp) of the move, up to second-order terms of multiplied prices (~1e-3 bp)
    assert r[3][1] == pytest.approx(1.0 + r[1][1], abs=2e-3)
    r = run2(*insert(base, extra(2, ll_mode=1)))
    assert list(r[0]) == [2, 2]                                   # symmetric protocol rejects both


def test_reputation_thins_flow_after_rejections_with_common_draws():
    value, psi = market()
    for k in range(10):
        value[100 + 50 * k:, EUR] *= 1 + 3e-4                     # repeated up-moves: client buys get rejected
    rows = np.repeat(np.arange(99, 600, 50), 2)
    n = rows.size
    req = dict(row=rows, pair=np.full(n, EURUSD), side=np.tile([1, 1], n // 2), z=np.ones(n), u=np.zeros(n))
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 1, True, 1.0, 0.0, 5.0, 0.0, lat=0, hold=1)
    more = list(extra(n, ll_mode=1, rep_rho=0.5, rep_g=5.0))
    more[0] = np.full(n, 0.5)                                     # u_rep: present while exp(-5 R) > 0.5
    r = run2(*insert(base, tuple(more)))
    assert (r[0] == 3).sum() > 0 and r[0][0] == 2
    first_absent = int(np.argmax(r[0] == 3))
    assert np.all(r[0][:first_absent] == 2)


def test_client_learning_moves_the_toxic_clients_price_and_the_gate_hedges_its_fills():
    """Client 1 always buys before a 2 bp rise and client 0 trades randomly: with learning, client 1's later quotes
    widen and, with the gate, its fills are hedged at once while client 0's are not."""
    n_rows = 6_000
    value, psi = market(n=n_rows)
    psi[:] = 0.01
    rows, sides, clients = [], [], []
    for k in range(40):
        r = 50 + 120 * k
        rows += [r, r + 1]
        sides += [1, 1 if k % 2 else -1]
        clients += [1, 0]
    for k in range(40):                                   # the market rises 2 bp a minute after each toxic buy
        value[50 + 120 * k + 600:, EUR] *= 1 + 2e-4
    rows = np.array(rows, np.int64)
    n = rows.size
    req = dict(row=rows, pair=np.full(n, EURUSD), side=np.array(sides, np.int64), z=np.ones(n), u=np.zeros(n))
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 1, False, 1e9, 0.0, 5.0, 0.0, lat=0)
    more = list(extra(n))
    more[12] = np.array(clients, np.int64)
    more[13] = np.zeros(2)                                 # prior 0 for both clients
    more[14] = 2.0                                         # prior weight 2 USD m
    more[15] = np.full(len(PAIRS), 0.05)                   # pair volatility, bp per sqrt(s)
    more[16], more[17] = 600, np.sqrt(60.0)
    more[18] = True
    r = run2(*insert(base, tuple(more)))
    toxic = np.array(clients) == 1
    assert r[1][toxic][-1] > r[1][toxic][0] + 0.5          # the toxic client's markup grew by more than half a bp
    assert abs(r[1][~toxic][-1] - r[1][~toxic][0]) < 0.3
    more[19] = True                                        # with the gate, the toxic client's late fills are hedged
    r2 = run2(*insert(base, tuple(more)))
    assert r2[10] > 0 and r[10] == 0


def test_memory_aware_quoting_follows_the_hawkes_state():
    """The desk is long 50m EUR. A 1m client buy is quoted at row 20 (expected flow near its mean) and at row 101,
    right after 50 requests arrived in one row (the flow multiplier at the top of the grid, where A is zero). The
    memory-aware desk skews like the fixed-A desk before the burst and does not skew after it."""
    value, psi = market(n=400)
    a_big = np.eye(D) * 5e-3
    rows = [10, 20] + [100] * 50 + [101]
    n = len(rows)
    req = dict(row=np.array(rows, np.int64), pair=np.full(n, EURUSD),
               side=np.array([-1, 1] + [1] * 50 + [1], np.int64),
               z=np.r_[50.0, 1.0, np.full(50, 1e-6), 1.0], u=np.r_[0.0, 1.0, np.ones(50), 1.0])
    base = args(value, psi, req, a_big, np.zeros(D), 1, False, 1e9, 0.0, 2.0, 0.1, lat=0)
    fixed = run2(*insert(base, extra(n)))
    more = list(extra(n))
    more[20] = True                                        # hk_on
    more[21] = np.array([1.0, 0, 0, 0, 0, 0])              # decay 1/s for tier 0
    more[22] = np.array([0.5, 0, 0, 0, 0, 0])              # branching
    more[23] = np.array([0.1, 0, 0, 0, 0, 0])              # immigrant rate
    more[24] = np.array([1.0, 0, 0, 0, 0, 0])              # weight
    more[25] = np.stack([a_big, np.zeros((D, D))])         # A(x) on the grid x = (0, 10)
    more[26] = np.zeros((2, D))
    more[27] = np.array([0.0, 10.0])
    mem = run2(*insert(base, tuple(more)))
    assert fixed[0][0] == 1 and mem[0][0] == 1             # the client sale filled: the desk is long EUR
    assert mem[1][1] == pytest.approx(fixed[1][1], abs=0.15)
    from g10desk.theory import optimal_markup
    unskewed = float(optimal_markup(0.1, 0.0, 2.0))       # A = 0: the markup is the adverse-selection quote alone
    assert mem[1][-1] == pytest.approx(unskewed, abs=1e-3)
    assert fixed[1][-1] < unskewed - 0.3                   # the fixed-A desk still discounts its offer when long


def test_win_ratio_gate_thins_rfq_flow_and_hit_ratio_targeting_tightens_quotes():
    """Tier 0 with a steep gate (midpoint 0.5) and a fast score: a desk whose quotes are hit 10% of the time sees its
    score fall and its requests disappear; with hit-ratio targeting the markup falls as the score drops below target."""
    value, psi = market(n=3_000)
    n = 400
    rows = np.arange(n, dtype=np.int64) * 7
    rng = np.random.default_rng(5)
    req = dict(row=rows, pair=np.full(n, EURUSD), side=rng.choice([-1, 1], n).astype(np.int64), z=np.ones(n),
               u=rng.uniform(size=n))
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 1, False, 1e9, 1.0, 3.0, 0.0, lat=0)
    more = list(extra(n))
    more[0] = rng.uniform(size=n)                          # u_rep
    for i, v in ((28, 0.05), (29, 0.1), (30, 60.0), (31, 0.5), (32, 0.6)):
        arr = np.zeros(6)
        arr[0] = v
        more[i] = arr                                      # wr_alpha, wr_gmin, wr_ups, wr_r0, wr_init for tier 0
    gated = run2(*insert(base, tuple(more)))
    assert (gated[0] == 3).sum() > n // 3                  # a low hit ratio drives most of the flow away
    more[33] = np.r_[4.0, np.zeros(5)]                     # hr_kappa
    more[34] = np.r_[0.55, np.zeros(5)]                    # hr_target
    target = run2(*insert(base, tuple(more)))
    present = target[0] != 3
    assert target[1][present][-1] < gated[1][0] - 0.3      # the quote tightened by more than 0.3 bp
    assert (target[0] == 3).sum() < (gated[0] == 3).sum()  # and kept more of the flow


def test_own_flow_signal_without_adverse_moves_changes_nothing():
    value, psi = market(vol=0.5, seed=4)
    req = requests(300, 5)
    base = list(args(value, psi, req, np.eye(D) * 2e-3, np.full(D, 0.01), 0, True, 0.4, 0.0, 2.0, 0.1, limit=20.0))
    base[11] = np.zeros(req["row"].size)                   # mu: no request carries an expected adverse move
    off = run2(*insert(tuple(base), extra(req["row"].size)))
    on = run2(*insert(tuple(base), signal_on(extra(req["row"].size))))
    for x, y in zip(off, on):
        assert np.array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("side2", [1, -1])
def test_own_flow_signal_tilts_the_next_quote_toward_the_informed_flow(side2):
    """M9b: after a client buys EUR with an expected adverse move of 0.1 bp, EUR is expected to rise, so the desk
    quotes a later client buy of EUR wider (it would sell EUR) and a later client sell tighter (it would buy EUR)."""
    value, psi = market()
    req = dict(row=np.array([10, 20], np.int64), pair=np.array([EURUSD, EURUSD]),
               side=np.array([1, side2], np.int64), z=np.array([1.0, 1.0]), u=np.array([0.0, 1.0]))
    b = np.zeros(D)
    base = args(value, psi, req, np.eye(D) * 2e-3, b, 1, False, 0.4, 0.0, 2.0, 0.1)
    off = run2(*insert(base, extra(2)))
    on = run2(*insert(base, signal_on(extra(2))))
    assert on[0][0] == off[0][0] == 1 and on[1][0] == off[1][0]     # the first request: filled, same quote
    assert (on[1][1] - off[1][1]) * side2 > 0.05                    # 50 x 0.1 bp e^(-1/60) / 60 = 0.082 bp
    assert np.array_equal(b, np.zeros(D))                           # the caller's B is not moved


def _after_a_fill(first_u, side1, side0=-1):
    """A tier-0 client trades 5 M EURUSD at row 10 (filled when first_u = 0: side0 = -1 sells EUR, so the desk is long
    EUR), then a tier-1 client asks for 1 M at row 20 (quoted, never hit)."""
    value, psi = market()
    req = dict(row=np.array([10, 20], np.int64), pair=np.array([EURUSD, EURUSD]),
               side=np.array([side0, side1], np.int64), z=np.array([5.0, 1.0]), u=np.array([first_u, 1.0]))
    return req, args(value, psi, req, np.eye(D) * 2e-3, np.zeros(D), 1, False, 0.4, 0.0, 2.0, 0.1)


def test_a_flat_ladder_does_not_depend_on_inventory():
    quotes = {}
    for first_u in (0.0, 1.0):                                      # the first request filled, or not
        for flat in ((), (1,)):
            req, base = _after_a_fill(first_u, 1)
            quotes[first_u, flat] = run2(*insert(base, readers_on(extra(2), [0, 1], [1.0, 1.0], flat=flat)))[1][1]
    assert quotes[0.0, (1,)] == quotes[1.0, (1,)]                   # flat: the same quote long 5 M or flat
    assert quotes[0.0, ()] != quotes[1.0, ()]                       # skewed: not


def test_a_reader_takes_the_side_that_hurts_the_desk():
    """M9: long EUR, the desk shows a lower ask; a reader who would have bought EUR (helping the desk) sells it instead
    and is quoted as a seller. Shown a flat ladder, the reader cannot read and stays a buyer."""
    req, base = _after_a_fill(0.0, 1)
    read = run2(*insert(base, readers_on(extra(2), [0, 1], [1.0, 0.0], rho=3.0, sref=0.01)))
    assert np.array_equal(req["side"], [-1, 1])                     # the caller's stream is not moved
    _, as_seller = _after_a_fill(0.0, -1)
    seller = run2(*insert(as_seller, readers_on(extra(2), [0, 1], [1.0, 1.0])))
    assert read[1][1] == seller[1][1]
    flat = run2(*insert(base, readers_on(extra(2), [0, 1], [1.0, 0.0], rho=3.0, sref=0.01, flat=(1,))))
    as_buyer = run2(*insert(base, readers_on(extra(2), [0, 1], [1.0, 1.0], flat=(1,))))
    assert flat[1][1] == as_buyer[1][1]


def test_volterra_riccati_mode_with_no_response_is_the_static_rule():
    """vr_on with zero responses quotes and hedges with a_grid[0], b_grid[0] at every row: the static rule, bit for bit."""
    value, psi = market(vol=0.5, seed=6)
    req = requests(300, 7)
    a = np.eye(D) * 2e-3
    b = np.full(D, 0.01)
    base = args(value, psi, req, a, b, 0, True, 0.4, 0.0, 2.0, 0.1, limit=20.0)
    static = run2(*insert(base, extra(req["row"].size)))
    more = _set(extra(req["row"].size), hk_on=True, hk_decay=np.full(6, 0.02), hk_branch=np.full(6, 0.4),
                hk_mu0=np.full(6, 0.01), hk_weight=np.ones(6), a_grid=np.stack([a, a]), b_grid=np.stack([b, b]),
                vr_on=1)                                   # zero responses
    vr = run2(*insert(base, more))
    for x, y in zip(static, vr):
        assert np.array_equal(np.asarray(x), np.asarray(y))


def test_state_feedback_quotes_a_request_from_the_memory_that_includes_it():
    """vr_on 2 quotes the first request with A from the memory that request has raised (arXiv:2608.02002, eq. 42),
    vr_on 1 from the memory before it (eq. 32); each equals the static rule with that A, second-order term included."""
    value, psi = market(vol=0.5, seed=6)
    req = requests(300, 7)
    a0, w, w2 = np.eye(D) * 2e-3, np.eye(D) * 1e-3, np.eye(D) * 5e-4
    b = np.zeros(D)
    decay, branch, mu0 = 0.02, 0.4, 0.01
    lam_bar = mu0 / (1 - branch)
    vr_w, vr_w2 = np.zeros((6, D, D)), np.zeros((6, 6, D, D))
    vr_w[0], vr_w2[0, 0] = w, w2
    first = {}
    for vr_on in (1, 2):
        more = _set(extra(req["row"].size), hk_on=True, hk_decay=np.full(6, decay), hk_branch=np.full(6, branch),
                    hk_mu0=np.full(6, mu0), hk_weight=np.ones(6), a_grid=np.stack([a0, a0]), b_grid=np.stack([b, b]),
                    vr_on=vr_on, vr_w=vr_w, vr_w2=vr_w2)   # every request is tier 0's
        res = run2(*insert(args(value, psi, req, a0, b, 0, False, 0.4, 0.0, 2.0, 0.1), more))
        first[vr_on] = res[1][0]
    for vr_on, exc in ((1, 0.0), (2, 1.0)):
        eps = (mu0 + branch * decay * exc) / lam_bar - 1.0
        static = run2(*insert(args(value, psi, req, a0 + eps * w + eps * eps * w2, b, 0, False, 0.4, 0.0, 2.0, 0.1),
                              extra(req["row"].size)))
        assert first[vr_on] == pytest.approx(static[1][0], rel=1e-12, abs=0.0)
    assert abs(first[1] - first[2]) > 1e-6 * abs(first[1])


def test_a_constant_schedule_is_the_static_rule_and_a_request_is_quoted_with_its_slots_coefficients():
    value, psi = market(vol=0.5, seed=8)
    req = requests(300, 9)
    a1, a2 = np.eye(D) * 2e-3, np.eye(D) * 5e-3
    b = np.full(D, 0.01)
    base = args(value, psi, req, a1, b, 0, False, 0.4, 0.0, 2.0, 0.1, limit=20.0)
    static = run2(*insert(base, extra(req["row"].size)))
    n_rows = value.shape[0]
    const = run2(*insert(base, _set(extra(req["row"].size), ab_rows=100, ab_a=np.repeat(a1[None], n_rows // 100 + 1, 0),
                                    ab_b=np.repeat(b[None], n_rows // 100 + 1, 0))))
    for x, y in zip(static, const):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    r0 = int(req["row"][0])                                              # the first request: q = 0
    sched_a = np.repeat(a1[None], n_rows, 0)
    sched_a[r0:] = a2
    switched = run2(*insert(base, _set(extra(req["row"].size), ab_rows=1, ab_a=sched_a,
                                       ab_b=np.repeat(b[None], n_rows, 0))))
    with_a2 = run2(*insert(args(value, psi, req, a2, b, 0, False, 0.4, 0.0, 2.0, 0.1, limit=20.0),
                           extra(req["row"].size)))
    assert switched[1][0] == with_a2[1][0] != static[1][0]


def test_linear_value_tables_quote_as_the_rule_they_encode_and_hedges_trade_the_tabulated_speed():
    value, psi = market(vol=0.0, seed=10)
    req = requests(300, 11)
    b = np.linspace(-0.02, 0.03, D)
    q0, dq, nq = -200.0, 1.0, 401
    grid = q0 + dq * np.arange(nq)
    v = -(b[:, None] * grid[None, :])[:, :, None]                       # V_i(q) = -b_i q, one impact node
    zero = np.zeros_like(v)
    base = args(value, psi, req, np.zeros((D, D)), b, 0, False, 0.4, 0.0, 2.0, 0.1)
    static = run2(*insert(base, extra(req["row"].size)))
    tables = run2(*insert(base, _set(extra(req["row"].size), nv_on=True, nv_v=v, nv_u=zero, nv_q0=q0, nv_dq=dq,
                                     nv_x0=np.zeros(D), nv_dx=np.ones(D), nv_nx=np.ones(D, np.int64))))
    assert np.allclose(tables[1], static[1], rtol=1e-12, atol=1e-12)      # the same quotes
    assert np.array_equal(tables[0], static[0])
    quiet = requests(5, 12)
    quiet["u"][:] = 1.0                                                  # never hit
    speed = np.zeros_like(v)
    speed[0] = 0.5                                                       # buy 0.5 M of EUR a second
    res = run2(*insert(args(value, psi, quiet, np.zeros((D, D)), np.zeros(D), 0, False, 0.4, 0.0, 2.0, 0.1),
                       _set(extra(5), nv_on=True, nv_v=zero, nv_u=speed, nv_q0=q0, nv_dq=dq, nv_x0=np.zeros(D),
                            nv_dx=np.ones(D), nv_nx=np.ones(D, np.int64))))
    n_hedges = (value.shape[0] - 1) // 10 + 1
    assert res[11][0] == pytest.approx(0.5 * n_hedges, rel=1e-12) and np.allclose(res[11][1:], 0.0)
    assert res[10] == pytest.approx(0.5 * n_hedges, rel=1e-12)


def test_under_the_fair_protocol_a_request_is_quoted_and_given_its_tolerance_by_the_joint_optimum():
    from g10desk.lastlook_hjb import best_quote, N_R
    value, psi = market(vol=0.5, seed=12)
    req = requests(300, 13)
    n = req["row"].size
    w = np.zeros((6, N_R))
    w[0] = -0.5 * np.linspace(0.0, 1.0, N_R)                             # tier 0's reputation value
    m, nu = np.full(n, -0.05), np.full(n, 0.12)
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 0, True, 0.4, 0.0, 2.0, 0.1)
    more = _set(extra(n, ll_mode=2, rep_rho=0.01, rep_g=0.1), ll_opt=True, ll_w=w, ll_m=m, ll_nu=nu)
    res = run2(*insert(base, more))
    j = -0.5 * 0.01                                                      # W(R_rej) - W(R) at R = 0
    d, e, _ = best_quote(0.0, 2.0, 0.1, j, req["z"][0], -0.05, 0.12)     # shadow price 0 plus mu = 0.1
    assert res[1][0] == pytest.approx(d, rel=1e-12)
    plain = run2(*insert(base, extra(n, ll_mode=2, rep_rho=0.01, rep_g=0.1)))
    assert res[1][0] != plain[1][0]


def test_the_neutral_tail_is_every_feature_off():
    from g10desk.sim2 import neutral_tail
    value, psi = market(vol=0.5, seed=22)
    req = requests(200, 23)
    n = req["row"].size
    base = args(value, psi, req, np.eye(D) * 2e-3, np.full(D, 0.01), 0, True, 0.4, 0.0, 2.0, 0.1, limit=20.0)
    more = extra(n)
    tail = neutral_tail(n, 6)
    assert len(more) - EXTRA_NAMES.index("sig_on") == len(tail)
    for x, y in zip(run2(*insert(base, more)), run2(*insert(base, more[:EXTRA_NAMES.index("sig_on")] + tail))):
        assert np.array_equal(np.asarray(x), np.asarray(y))


def _filter(gain=0.0, decay=0.0, drift=0.0, cs=0.0, cq=0.0, c0=0.0, w_tier0=-1.0):
    """br_* arguments acting on EUR only, tier 0's fills weighted w_tier0 (-1: the client's purchase)."""
    g, dc, dr = np.zeros(D), np.zeros(D), np.zeros(D)
    g[EUR], dc[EUR], dr[EUR] = gain, decay, drift
    w = np.zeros(6)
    w[0] = w_tier0

    def tab(x):
        t = np.zeros((1, D))
        t[0, EUR] = x
        return t
    return dict(br_on=True, br_cs=tab(cs), br_cq=tab(cq), br_c0=tab(c0), br_gain=g, br_decay=dc, br_drift=dr, br_w=w)


def test_filtered_flow_hedging_trades_the_filters_impulse_response_to_one_fill():
    """F9, F7: a tier-0 client buys 5 M EUR at row 15; EUR's signal jumps by gain x 5, decays at br_decay a second,
    and each hedge (every 10 rows, 1 s) buys br_cs x signal x 1 s."""
    value, psi = market()
    req = dict(row=np.array([15], np.int64), pair=np.array([EURUSD]), side=np.array([1], np.int64),
               z=np.array([5.0]), u=np.array([0.0]))
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 0, False, 0.4, 0.0, 2.0, 0.1)
    gain, decay = 0.3, 0.05
    res = run2(*insert(base, _set(extra(1), **_filter(gain=gain, decay=decay, cs=1.0))))
    assert res[0][0] == 1
    rows = np.arange(0, value.shape[0], 10)
    rows = rows[rows >= 15]
    expected = (gain * 5.0 * np.exp(-decay * 0.1) ** (rows - 15)).sum()
    assert res[10] == pytest.approx(expected, rel=1e-10)
    assert res[11][EUR] == pytest.approx(-5.0 + expected, rel=1e-10)


def test_the_filters_drift_and_the_inventory_and_constant_terms():
    """With no fills the signal follows its drift towards gain x drift / decay; with only the inventory and constant
    terms each hedge moves q by c0 + cq q, so q tends to -c0 / cq."""
    value, psi = market()
    quiet = dict(row=np.array([5], np.int64), pair=np.array([EURUSD]), side=np.array([1], np.int64),
                 z=np.array([1.0]), u=np.array([1.0]))                  # never hit
    base = args(value, psi, quiet, np.zeros((D, D)), np.zeros(D), 0, False, 0.4, 0.0, 2.0, 0.1)
    gain, decay, drift = 0.5, 0.02, 0.8
    res = run2(*insert(base, _set(extra(1), **_filter(gain=gain, decay=decay, drift=drift, cs=1.0))))
    rows = np.arange(0, value.shape[0], 10)
    expected = (gain * drift / decay * (1.0 - np.exp(-decay * 0.1) ** rows)).sum()
    assert res[10] == pytest.approx(expected, rel=1e-10)
    res = run2(*insert(base, _set(extra(1), **_filter(cq=-0.1, c0=1.0))))
    assert res[11][EUR] == pytest.approx(10.0 * (1.0 - 0.9 ** rows.size), rel=1e-12)
    assert np.allclose(res[11][1:], 0.0)


def _rl_par(offset=0.0, log_mult=0.0):
    """Network parameters whose mean action is (offset, log_mult) in every state: a zero output layer whose bias sits
    at the sigmoid's preimage."""
    p = hsn.init_params(0)
    p["w3"][:] = 0.0
    u = (np.array([offset / hsn.OFFSET_MAX, log_mult / hsn.LOG_SKEW_MAX]) + 1.0) / 2.0
    p["b3"][:] = np.log(u / (1.0 - u))
    return hsn.pack(p)


def _rl(n, par, eps=None, log=False, sigma=None, pscale=None):
    """rl_* arguments for n requests and the log arrays run2 fills."""
    m = n if log else 1
    logs = dict(rl_gaps=np.zeros((m, hsn.C, hsn.L)), rl_sc=np.zeros((m, hsn.N_SCALAR)), rl_act=np.zeros((m, 2)),
                rl_cum=np.zeros((m, 2)), rl_dec=np.zeros(m, np.bool_), rl_end=np.zeros(2))
    kw = dict(rl_on=True, rl_par=par, rl_eps=np.zeros((n, 2)) if eps is None else eps,
              rl_sigma=np.zeros((D, D)) if sigma is None else sigma, rl_pscale=np.ones(n) if pscale is None else pscale,
              rl_log=log, **logs)
    return kw, logs


def test_a_network_with_zero_actions_is_the_base_rule_and_its_actions_move_the_quote_as_c11s_residuals():
    """F11: zero actions quote as the base rule, bit for bit; actions (0.3, 0.4) quote the first request as the base
    rule with A and B scaled by exp(0.4) and the markup raised by 0.3 times the pair's spread scale (2 here)."""
    value, psi = market(vol=0.5, seed=14)
    req = requests(300, 15)
    n = req["row"].size
    a, b = np.eye(D) * 2e-3, np.full(D, 0.01)
    base = args(value, psi, req, a, b, 0, True, 0.4, 0.0, 2.0, 0.1, limit=20.0)
    plain = run2(*insert(base, extra(n)))
    kw, _ = _rl(n, _rl_par())
    zero = run2(*insert(base, _set(extra(n), **kw)))
    for x, y in zip(plain, zero):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    kw, _ = _rl(n, _rl_par(0.3, 0.4), pscale=np.full(n, 2.0))
    moved = run2(*insert(base, _set(extra(n), **kw)))
    scaled = list(args(value, psi, req, a * np.exp(0.4), b * np.exp(0.4), 0, True, 0.4, 0.0, 2.0, 0.1, limit=20.0))
    scaled[11] = np.full(n, 0.1 + 0.3 * 2.0)                            # mu plus the offset times the spread scale
    ref = run2(*insert(tuple(scaled), extra(n)))
    assert moved[1][0] == pytest.approx(ref[1][0], rel=1e-12)
    assert moved[1][0] != plain[1][0]


def test_the_network_logs_its_states_draws_and_reward_parts():
    value, psi = market(vol=0.5, seed=16)
    req = requests(200, 17)
    n = req["row"].size
    base = args(value, psi, req, np.eye(D) * 2e-3, np.full(D, 0.01), 0, False, 0.4, 0.0, 2.0, 0.1, limit=20.0)
    eps = np.random.default_rng(18).standard_normal((n, 2))
    kw, logs = _rl(n, _rl_par(0.2, -0.3), eps=eps, log=True, sigma=np.eye(D) * 0.01)
    res = run2(*insert(base, _set(extra(n), **kw)))
    std = np.exp(hsn.log_std_of(_rl_par()))
    assert logs["rl_dec"].all()
    assert np.allclose(logs["rl_act"], np.array([0.2, -0.3]) + std * eps, rtol=0.0, atol=1e-12)   # unclipped draws
    assert np.array_equal(logs["rl_cum"][0], [0.0, 0.0])                # nothing traded and no risk before the first
    assert np.all(np.diff(logs["rl_cum"][:, 1]) >= 0.0)
    assert logs["rl_end"][0] == res[6] + res[7] - res[8] - res[9]       # the run's total P&L
    assert logs["rl_end"][1] >= logs["rl_cum"][-1, 1] > 0.0
    t = req["row"] * 0.1
    ch = np.where(req["side"] > 0, 0, 1)                                # every request is tier 0's
    for k in (n // 2, n - 1):
        same = np.nonzero(ch[:k] == ch[k])[0][-hsn.L:]                 # the channel's last L arrivals before k
        gaps = logs["rl_gaps"][k, ch[k]]
        assert np.allclose(np.sort(gaps[np.isfinite(gaps)]), np.sort(t[k] - t[same]), rtol=0.0, atol=1e-9)
        assert np.isinf(logs["rl_gaps"][k, 2:]).all()                  # no other tier's channel has arrivals
        sc = logs["rl_sc"][k]
        assert sc[0] == req["side"][k] and sc[1] == pytest.approx(np.log(req["z"][k]))
        assert sc[3] == pytest.approx(0.1) and sc[5] == pytest.approx(req["row"][k] / value.shape[0])
        assert sc[6] == 1.0 and sc[7:].sum() == 0.0


def test_the_risk_integral_of_a_held_position():
    """One fill leaves the desk short 5 M EUR, never hedged (mode 1, no limit), on a still market: the integral of
    q' Sigma q dt is 25 Sigma_EUR,EUR times the time it is held."""
    value, psi = market()
    req = dict(row=np.array([100], np.int64), pair=np.array([EURUSD]), side=np.array([1], np.int64),
               z=np.array([5.0]), u=np.array([0.0]))
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 1, False, 0.4, 0.0, 2.0, 0.1)
    kw, logs = _rl(1, _rl_par(), sigma=np.eye(D) * 0.02)
    res = run2(*insert(base, _set(extra(1), **kw)))
    assert res[11][EUR] == -5.0
    assert logs["rl_end"][1] == pytest.approx(25.0 * 0.02 * 0.1 * (value.shape[0] - 100), rel=1e-12)


def test_a_micro_price_shift_moves_the_quote_but_not_the_last_look_reference():
    """Each request is quoted around its mid moved by 0.7 bp; a symmetric last look with zero tolerance on a still
    market accepts every fill, so it measures the move from the unmoved mid."""
    value, psi = market()
    req = requests(100, 19)
    req["u"][:] = 0.0                                                   # every quote is hit
    n = req["row"].size
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 1, True, 0.0, 0.0, 2.0, 0.1)
    res = run2(*insert(base, _set(extra(n), ref_on=True, ref_shift=np.full(n, 0.7))))
    assert (res[0] == 1).all()
    s, dl = req["side"], res[1]
    assert np.allclose(res[3] / req["z"], s * ((1 + 0.7e-4) * (1 + s * dl * 1e-4) - 1) * 1e4, rtol=1e-9, atol=1e-9)
    plain = run2(*insert(base, extra(n)))
    assert np.array_equal(plain[1], dl) and not np.allclose(plain[3], res[3])


def test_a_coefficient_schedule_keeps_its_b_path_under_the_own_flow_signal():
    """With the own-flow signal on and no adverse moves to signal, a schedule whose B changes through the day quotes
    and hedges as the schedule alone: the signal adjusts the scheduled B, not the first slot's."""
    value, psi = market(vol=0.5, seed=20)
    req = requests(300, 21)
    n, n_rows = req["row"].size, value.shape[0]
    a = np.eye(D) * 2e-3
    base = list(args(value, psi, req, a, np.zeros(D), 0, False, 0.4, 0.0, 2.0, 0.1, limit=20.0))
    base[11] = np.zeros(n)                                              # no expected adverse moves
    slots = n_rows // 100 + 1
    sched = dict(ab_rows=100, ab_a=np.repeat(a[None], slots, 0), ab_b=np.linspace(-0.05, 0.05, slots)[:, None] * np.ones(D))
    alone = run2(*insert(tuple(base), _set(extra(n), **sched)))
    with_signal = run2(*insert(tuple(base), signal_on(_set(extra(n), **sched))))
    for x, y in zip(alone, with_signal):
        assert np.array_equal(np.asarray(x), np.asarray(y))


def _lq_coefficients(seed, d=D):
    """Random coefficients of the multi-currency impact-aware rule: H symmetric with a dominant diagonal, so the hedge's
    objective is concave."""
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(d, d))
    h = m @ m.T * 2e-3 + np.diag(rng.uniform(0.02, 0.05, d))
    return dict(lq_qx=rng.normal(0.0, 0.3, (d, d)), lq_h=h, lq_cq=-2.0 * h + rng.normal(0.0, 1e-3, (d, d)),
                lq_cx=rng.normal(0.0, 0.5, (d, d)), lq_c0=rng.normal(0.0, 0.05, d))


def test_the_impact_aware_rule_hedges_its_objectives_optimum_and_quotes_with_the_displacement():
    """One fill at row 0 (the client sells 20 M EURUSD), the rule's hedge at once, a second request at row 1. The hedge
    is impact_lq.hedge's at the position the fill left (the displacement it leaves, decayed for one row, gives it
    back), and with A = B = 0 the second request's shadow price is its leg's displacement term alone."""
    from g10desk import impact_lq, theory
    value, psi = market(n=2)
    req = dict(row=np.array([0, 1]), pair=np.array([EURUSD, EURUSD]), side=np.array([-1, 1]), z=np.array([20.0, 5.0]),
               u=np.array([0.0, 0.99]))
    kappa, rho_t = 0.005, 0.0116
    lq = _lq_coefficients(3)
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 0, False, 1e9, -1.0, 1.5, 0.01, lat=0)
    r = run2(*insert(base, _set(extra(2, kappa=kappa, rho_t=rho_t), lq_on=True, **lq)))
    assert r[0][0] == 1
    q = np.zeros(D)
    q[EUR] = 20.0                                                       # the desk bought 20 M EUR
    ctl = dict(cq=lq["lq_cq"], cx=lq["lq_cx"], c0=lq["lq_c0"], h=lq["lq_h"])
    v = impact_lq.hedge(ctl, q, np.zeros(D), psi[0])
    assert np.count_nonzero(v) >= 3                                     # it hedges through several currencies
    tra = kappa * v * np.exp(-rho_t * 0.1)                              # displacement after one row's decay
    assert np.allclose(r[12], tra, rtol=1e-9, atol=1e-15)
    assert r[10] == pytest.approx(np.abs(v).sum(), rel=1e-9)
    p = -1.0 * (lq["lq_qx"] @ tra)[EUR]                                 # the client buys EUR: v_EUR = -z, s = +1
    assert abs(p) > 1e-3
    assert r[1][1] == pytest.approx(theory.optimal_markup(p + 0.1, -1.0, 1.5), rel=1e-12)


def test_without_impact_the_rule_is_mode_0s_hedge():
    """kappa = 0: the rule's coefficients for the quadratic value -q'Aq - q'B (H = A + eta / dt_h, c = -2Aq - B) hedge
    and quote as mode 0 does, up to the order of the sums."""
    value, psi = market(vol=0.5, seed=31)
    req = requests(400, 32)
    n = req["row"].size
    rng = np.random.default_rng(33)
    m = rng.normal(size=(D, D))
    a, b, eta = m @ m.T * 2e-3 + np.eye(D) * 5e-3, rng.normal(0, 0.05, D), 0.05
    base = args(value, psi, req, a, b, 0, True, 0.4, 0.0, 2.0, eta, limit=20.0)
    plain = run2(*insert(base, extra(n)))
    lq = dict(lq_qx=np.zeros((D, D)), lq_h=a + np.eye(D) * eta / 1.0, lq_cq=-2.0 * a, lq_cx=np.zeros((D, D)), lq_c0=-b)
    rule = run2(*insert(base, _set(extra(n), lq_on=True, **lq)))
    assert np.array_equal(plain[0], rule[0]) and plain[10] > 0
    for i in (1, 3, 4, 5, 6, 7, 8, 9, 10, 11):
        assert np.allclose(np.asarray(plain[i]), np.asarray(rule[i]), rtol=1e-9, atol=1e-9)


def _ro(n_rows, **kw):
    """The risk layer's arguments, neutral unless given."""
    ro = dict(ro_on=True, ro_keep=0.99, ro_var=np.full(D, 1e-3), ro_vcap=1.0, ro_dd=0.0, ro_dmult=1.0,
              ro_ev=np.ones(n_rows), ro_cap=np.zeros(D), ro_ba=np.zeros(D))
    ro.update(kw)
    return ro


def _layer_case(seed=40):
    value, psi = market(vol=0.5, seed=seed)
    req = requests(400, seed + 1)
    rng = np.random.default_rng(seed + 2)
    m = rng.normal(size=(D, D))
    a, b = m @ m.T * 2e-3 + np.eye(D) * 5e-3, rng.normal(0, 0.05, D)
    return value, psi, req, a, b, rng.normal(0, 0.03, D)


def test_a_constant_layer_multiplier_is_the_static_rule_at_the_scaled_coefficients():
    value, psi, req, a, b, b_a = _layer_case()
    n, n_rows = req["row"].size, value.shape[0]
    base = args(value, psi, req, a, b, 0, True, 0.4, 0.0, 2.0, 0.05, limit=20.0)
    plain = run2(*insert(base, extra(n)))
    neutral = run2(*insert(base, _set(extra(n), **_ro(n_rows, ro_ba=b_a))))
    for x, y in zip(plain, neutral):
        assert np.array_equal(np.asarray(x), np.asarray(y))                     # s = 1 throughout: nothing moves
    scaled = run2(*insert(args(value, psi, req, 2.0 * a, b + (2.0 - 1.0) * b_a, 0, True, 0.4, 0.0, 2.0, 0.05, limit=20.0),
                          extra(n)))
    layer = run2(*insert(base, _set(extra(n), **_ro(n_rows, ro_ba=b_a, ro_ev=np.full(n_rows, 2.0)))))
    for x, y in zip(scaled, layer):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    assert not np.array_equal(plain[11], layer[11])


def test_volatility_beyond_the_calibrated_level_raises_the_multiplier_to_its_cap_and_never_below_one():
    value, psi, req, a, b, b_a = _layer_case(43)
    n, n_rows = req["row"].size, value.shape[0]
    base = args(value, psi, req, a, b, 0, True, 0.4, 0.0, 2.0, 0.05, limit=20.0)
    hot = run2(*insert(base, _set(extra(n), **_ro(n_rows, ro_ba=b_a, ro_var=np.full(D, 1e-14), ro_vcap=3.0))))
    ev = np.full(n_rows, 3.0)
    ev[0] = 1.0                                                                  # the first row has no return yet
    by_hand = run2(*insert(base, _set(extra(n), **_ro(n_rows, ro_ba=b_a, ro_ev=ev))))
    for x, y in zip(hot, by_hand):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    calm = run2(*insert(base, _set(extra(n), **_ro(n_rows, ro_ba=b_a, ro_var=np.full(D, 1e6), ro_vcap=3.0))))
    plain = run2(*insert(base, extra(n)))
    for x, y in zip(plain, calm):                                                # held at 1, never below
        assert np.array_equal(np.asarray(x), np.asarray(y))


def test_the_drawdown_limit_acts_only_once_tripped_and_the_caps_hold_at_every_snapshot():
    value, psi, req, a, b, b_a = _layer_case(46)
    n, n_rows = req["row"].size, value.shape[0]
    base = args(value, psi, req, a, b, 0, True, 0.4, 0.0, 2.0, 0.05, limit=20.0)
    plain = run2(*insert(base, extra(n)))
    never = run2(*insert(base, _set(extra(n), **_ro(n_rows, ro_ba=b_a, ro_dd=1e12, ro_dmult=2.0))))
    tripped_no_effect = run2(*insert(base, _set(extra(n), **_ro(n_rows, ro_ba=b_a, ro_dd=1e-9, ro_dmult=1.0))))
    tripped = run2(*insert(base, _set(extra(n), **_ro(n_rows, ro_ba=b_a, ro_dd=1e-9, ro_dmult=2.0))))
    for x, y, z in zip(plain, never, tripped_no_effect):
        assert np.array_equal(np.asarray(x), np.asarray(y)) and np.array_equal(np.asarray(x), np.asarray(z))
    assert not np.array_equal(plain[11], tripped[11])
    cap = np.full(D, 0.5)
    capped = run2(*insert(base, _set(extra(n), **_ro(n_rows, ro_ba=b_a, ro_cap=cap))))
    assert np.abs(capped[4]).max() <= 0.5 + 1e-12 < np.abs(plain[4]).max()


def test_the_layer_is_refused_beside_a_rule_that_moves_its_coefficients():
    value, psi, req, a, b, b_a = _layer_case()
    n, n_rows = req["row"].size, value.shape[0]
    base = args(value, psi, req, a, b, 0, True, 0.4, 0.0, 2.0, 0.05, limit=20.0)
    with pytest.raises(ValueError):
        run2(*insert(base, signal_on(_set(extra(n), **_ro(n_rows, ro_ba=b_a)))))
