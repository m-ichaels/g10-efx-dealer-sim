# Method

Every section names the code that implements it and the tests that check it. Units throughout: positions in USD
millions of each currency's value, prices and markups in basis points, money in bp x USD m (USD 100), time in seconds.
Client flow is simulated; no P&L figure in this repository is a measurement.

## M0 Data

- Sources (`g10desk/data/`): histdata.com monthly tick files for 16 pairs (nine USD pairs, seven crosses), 1 Nov 2025 to
  31 Oct 2026 (October ends on 23 Oct) and four stress months (Jan 2015, Oct 2016, Aug 2024, Apr 2025); Dukascopy's
  hourly files for the prototype's session (28 Oct 2026) and for cross-checks. Raw files are git-ignored;
  Parquet (zstd, delta-encoded integer points) per pair and UTC day.
- Clock: histdata's stamps are UTC-5 or UTC-4 and switch at weekends, on no single rule. The offset is measured per
  trading week from the data (the FX week opens and closes at 17:00 New York time; the gap between that instant and the
  raw stamp of the first Sunday or last Friday tick), from EURUSD, confirmed by USDJPY in every week. With it histdata
  equals Dukascopy tick for tick on 17 Jun 2026 in all nine USD pairs (`scripts/cross_source_check.py`).
- Resolution: millisecond stamps from November 2025 to 26 June 2026, whole seconds from 29 June (`results/m0/
  resolution.csv`); the evaluation that needs sub-second prices uses April to June only (`docs/prereg.md`,
  amendment), whose last two days are therefore whole-second (`docs/prereg.md`, correction of 2 Nov).
- Checks (`scripts/m0_qc.py`, `results/m0/`): coverage of expected trading hours, timestamp resolution by month,
  crossed and locked quotes, spikes that revert, weekend gaps and the 17:00 New York rollover, session profiles of
  spread and volatility, triangular consistency of the crosses, byte-identical regeneration.
- Market window (`g10desk/market.py`): the nine USD pairs on a 100 ms grid, last quote carried forward; each
  currency's USD value; crosses priced from their legs.

## The desk model (M3, M4, M5; `g10desk/theory.py`)

A request of class k (tier, pair, side, size z_k) arrives at rate lambda_k and, quoted at markup delta, trades with
probability f_k(delta) = 1 / (1 + exp(alpha_k + beta_k delta)), moving the desk's currency vector by v_k (a cross moves
two currencies). Fills from informed tiers carry an expected adverse move mu_k. The desk is charged
(gamma / 2) q' Sigma q per second and hedges each currency against USD at rate xi at cost psi |xi| + eta xi^2.

- Quote problem: H_k(p) = sup_delta f_k(delta)(delta - p) = W(e^-(1 + alpha + beta p)) / beta, optimal markup
  p + (1 + W) / beta, hit probability W / (1 + W) (Lambert W; tested against a grid search).
- Quadratic approximation: with H_k expanded to second order at mu_k and the hedging cost quadratic, the value function
  theta(q) = -q'Aq - q'B - C solves the HJB exactly: A M A = (gamma / 2) Sigma with M = sum_k 2 a2_k lambda_k v_k v_k' / z_k
  + N^-1, so A = M^-1/2 (M^1/2 (gamma / 2) Sigma M^1/2)^1/2 M^-1/2, and B solves a linear system (tested on the HJB
  residual; one currency without hedging reduces to arXiv:2601.13421's closed form, omega = sigma sqrt(2 gamma xi)).
- Controls: quotes delta*(p_k(q) + mu_k) with p_k(q) = (2 v_k'Aq + v_k'Av_k + v_k'B) / z_k (skew, pricing ladder,
  one-sided flow); each second the hedge v maximises theta(q + v) - psi |v| - eta v^2 / dt (coordinate descent: a dead
  zone that warehouses small positions, and hedging through correlated currencies).
- Risk (M4): hourly 99% VaR of the inventory P&L from the position at the start of the hour and the calibration
  covariance, backtested with Kupiec's test (`g10desk/analysis.py`).
- Reproductions: arXiv:2112.02269's EURUSD example (`scripts/reproduce_2112_02269.py`).

## The simulator (`g10desk/sim2.py`, C++ in `cpp/`)

One event loop on the 100 ms grid for every policy: revaluation of positions at the real mids (and the desk's own
price displacement), last-look settlements, quoting of new requests at the mid seen `lat` rows earlier, hits decided by
pre-drawn uniforms, hedging every second. Exact P&L attribution (spread capture, inventory, hedging half-spread and
impact) reconciles with an independent cash-and-holdings ledger to 1e-10. With every extension switched off the loop
equals `g10desk/sim.py`'s, which the C++ port matches bit for bit (`tests/test_core.py`).

- M1 impact: the desk's own hedging displaces each currency's price (Obizhaeva-Wang): a trade of v walks a block book
  (cost kappa v^2 / 2), moves the price by kappa v, of which a share decays at rate rho. The displacement moves every
  price the desk and its clients see. A TWAP's cost matches the closed form to second order (`tests/test_sim2.py`).
- M6 last look: symmetric (reject moves either way beyond a tolerance) or the fair protocol of arXiv:2603.07752
  (reject adverse moves, pass favourable ones beyond the tolerance to the client); positions change only after the
  hold, so the held request's information is not used. Reputation: rejections lower future flow (arXiv:2603.07752).
- M7 toxicity: each request belongs to a named client whose informed share varies around its tier's; the desk learns
  each client's adverse move online from 60-second markouts (a normal posterior shrunk to the tier estimate) and, with
  the gate, hedges at once the fills of clients whose expected adverse move exceeds the half-spread (the decision of
  arXiv:2407.04510, internalise or externalise on filtered toxicity, applied per client).
- M8 memory: the desk tracks each tier's Hawkes intensity from the requests it sees and quotes and hedges with A and B
  interpolated at the expected flow over the inventory's relaxation time (a memory-aware form of the quadratic
  approximation, C8). The paper's rule itself is "M8 in full" below (F8, F8b).
- M9b own flow as a signal: the desk reads its own fills as information about prices, as the broker of
  arXiv:2401.05257 and 2506.08992 trades on its informed clients' flow. Each fill adds its request's expected adverse
  move (C3's walk-forward tier estimate, bp) to the signal of the pair's currencies (half each for a cross), decaying
  with the 60-second markout horizon H, so signal / H is the drift m the desk expects (bp a second). A drift adds q'm
  to the stationary HJB; with A and M unchanged the linear term moves to B - (A M)^-1 m (`tests/test_theory.py`), so the
  quotes lean towards, and the hedges leave room for, the positions the informed flow says will gain. Fills from
  different clients are summed as if their information were independent.
- M9 skew readers (exploratory; arXiv:2508.20225's price reading in the reader model of the fxmm engine of github.com/m-ichaels/fx-skew-internalisation): in
  the reader world the hedge-fund tier reads the desk's position from the inventory skew s it is shown (bp) and
  trades against it: a request on the side that would reduce the desk's risk moves to the other side with probability
  rho |s| / (2 A_EUR Q), with fxmm's rho = 3 and Q = 20 M (pre-drawn uniforms, so every policy meets the same draws).
  The M9 policy shows that tier a ladder without the inventory term (2508.20225's "No Skew"), which leaves it nothing
  to read; the other tiers keep the full skew. Checks: with no readers the loop is bit-identical to C3's; a flat
  ladder's quotes do not depend on inventory; a reader's helpful-side request is quoted as the other side
  (`tests/test_sim2.py`). fxmm's numerical HJB, ported line for line (`g10desk/reader_hjb.py`: relative value
  iteration, the readers' bid and ask chosen jointly), reproduces the engine's published quote tables exactly: every
  bid, ask and hedge of its HJB_2023, HJB_noread and HJB tables at the published settings (sigma 0.3 pips/sqrt(s),
  gamma 0.02, psi 0.15; `tests/test_reader_hjb.py`, fixture: fx-skew-internalisation's results/quotes.json at
  a125ab5). On those tables reading withdraws the reader tier's skew from 0.056 to 0.0022 pips per M (|q| <= 10 M)
  while the other tiers' slopes move by under 0.003; the engine's method note quotes the same pattern rounded (0.050
  to 0.005). The two policies are compared in the reader world outside Holm's correction.
- M11 franchise: RFQ flow gated by the desk's win-ratio score (arXiv:2607.11328, Table 1 gate); hit-ratio targeting
  lowers a quote's inventory cost by kappa (target - score) (the dual shift of arXiv:2604.20406).
- M12 learning challenger: walk-forward cross-entropy policy search over seven residuals of the control rule (skew
  scale, five tier markup offsets, last-look tolerance scale), trained each month on calibration days only, starting
  from the control rule itself.

## M4 in full: the seasonal covariance forecast (`g10desk/seasonal.py`, `scripts/acceptance_m4_full.py`)

The first family's forecast pools the 20 calibration days' 30-second covariance and uses it at every hour. Here
currency i's variance rate in the 5-minute interval n of day d is sigma_d,i^2 s_i(n)^2 / W (W the 50,400-second
window), and the covariance adds the hourly correlation of standardised returns:

- Daily level: Corsi's HAR-RV (Journal of Financial Econometrics 7(2), 2009, 174-196), eq. 8: the realised
  volatility of day t + 1 (eq. 3, the square root of the sum of squared 30-second log returns over the window) on a
  constant and the day's, 5-day and 22-day average realised volatility (eq. 4), by OLS per currency on every complete
  day before d from 3 Nov 2025. The variance forecast is the squared volatility forecast plus the residual variance.
- Intraday pattern: Andersen and Bollerslev's FFF regression (NBER Working Paper 5783, 1996, eqs. 1-4 and 6, read from
  the scanned working paper; Journal of Finance 53(1), 1998). On the 20 calibration days' 5-minute returns, the
  regressand is 2 log|R - Rbar| - log(sigma_t^2 / N), with sigma_t the day's realised volatility (eq. 6, with the
  realised level in place of a daily GARCH estimate) and returns below 0.00036% set to zero first (their footnote 17).
  The regressors are the cosines and sines of 2 pi p n / 288 for p = 1..P (n the interval of the UTC day; mu1 = mu2 = 0
  as their footnote 16 imposes) and dummies for the interval holding 8:30 or 10:00 New York (US data) or 16:00 London
  (the WM/R fix) and the interval after, on every day (no release calendar), each clock with its own daylight saving.
  OLS, P by BIC over 1..12. The pattern is s(n) = exp(f(n) / 2), scaled so that s^2 averages one over the window. That
  normalisation preserves the daily variance; the paper's own normalisation is not on the pages read and is not used.
- Correlation: by hour of the window, of the calibration days' 30-second returns divided by the day's realised
  volatility and the pattern.
- The desk: under a covariance that changes through the day the value function's coefficients follow
  dA/dt = A M A - (gamma / 2) Sigma(t) and dB/dt = A (c1 + T[A] + M B), integrated backward from 21:00, where they start
  at the stationary solution for the last interval's covariance (the desk carries on). The integration is RK4 on
  0.25-second steps, with Sigma constant within each 5-minute interval. A and B are stored every 10 s and the
  simulator interpolates them row by row. Checks (`tests/test_seasonal.py`): HAR recovers a simulated process's
  coefficients; the FFF regression recovers a known pattern and an event spike; event intervals follow each market's
  clock; under a constant covariance the day's solution is the stationary one; the step has converged; away from a
  change the solution sits at the stationary one for that interval's covariance.
- Gamma for the seasonal rules: the registered rule (80% internalisation on the five days before the sample, the same
  streams), applied to the seasonal multi-currency rule.

Out of sample on the 60 evaluation days (`results/full/acceptance_m4_full.json`), against the pooled forecast on the
same realised measure: the seasonal forecast tracks hourly variance far better (Mincer-Zarnowitz slope and R^2 for an
equal-weight book, random portfolios alike) and daily variance somewhat better. Both overstate the level, since the
sample's months were calmer than the HAR's history. The hourly 99% VaR's coverage and independence tests are mixed.

## C6 in full: the transient-impact HJB solved numerically (`g10desk/impact_hjb.py`; arXiv:2601.13421)

The first family's impact-aware rule was the paper's closed form (eqs. 16-19: the quote Hamiltonian expanded to second
order, the execution Hamiltonian dropped from the value function, footnote 6), carried to nine currencies; its P&L
diverged on some days (C6 invalid). The paper itself solves its HJB numerically (eq. 11, "explicit Euler scheme"), on
one currency pair. F6 does the same per currency:
0 = -beta x (q + dV/dx) - gamma sigma^2 q^2 / 2 + H_E(p_E) + sum_k lambda_k z_k H_k(D_k V), with the exact quote
Hamiltonian of each request class's logistic hit curve at its adverse-selection shift (Lambert W, evaluated in log form
where the exponential would overflow) and the exact execution Hamiltonian H_E(p) = (|p| - psi)_+^2 / (4 eta),
p_E = k (q + dV/dx) + dV/dq (eqs. 12-13).

- Solution: the stationary equation by policy iteration on a grid of inventory (1 M steps, +-150 M) and impact state
  (15 points spanning the displacement of 200 M traded at once either way), with upwind differences, the request jumps at their fill rates (a jump between nodes split
  linearly), and a discount of 1e-6 a second so each policy's linear system is well posed. The policy step maximises
  the upwind-discretised Hamiltonian region by region (buying or selling, impact rising or falling): central
  differences there made the iteration diverge. It converges in 14-20 iterations, the speed changing by less than
  1e-6 M/s.
- A request moves each currency it touches by its size (positions in USD value); a cross's other leg enters at its
  shadow price at the other currency's mean state, iterated once across currencies from the closed form's.
- The desk quotes from the value tables (each leg's V(q, x) - V(q + v, x), bilinear) and hedges each second at the
  tabulated speed. Both F6 rules price the hedge's book-walking cost, kappa v^2 / 2 a one-second hedge, as eta +
  kappa / 2, as the first family's impact-blind rule does; the aware rule also carries the transient impact state.
- The paper's model is one currency pair, so both F6 rules are per currency and neither has the cross-currency risk
  terms of the first family's rules; F6 compares the two with each other, and the context comparison shows the
  per-currency rule against the first family's multi-currency impact-blind rule.
- Gamma. With the hedge's spread in its value function, inventory inside the no-hedge zone is worked off only by
  client flow, so the numerical rule values inventory far more steeply than the closed form, whose value function
  assumes small hedges cost nothing: at the first family's gamma it internalises about 31% against 83%. F6 therefore
  applies the registered gamma rule (80% internalisation on the five days before the sample) to its blind rule, on a
  grid reaching down to 1e-4.
- Checks (`tests/test_impact_hjb.py`): the log-form Lambert W matches theory's and extends past its overflow; with no
  spread and no impact the value's slope is the closed form's within 5% at 8 and 16 M; the impact-aware desk buys
  back after its own selling has pushed the price down (and the reverse), and hedges a long position more slowly than
  the blind one.

## The risk layer (`g10desk/overlay.py`, `harness.risk_layer_policies`)

A layer on C3's rule that moves its risk with conditions, every setting derived from the rule's theory or estimated
walk-forward; none is chosen by hand.
- Each row the simulator sets A = s A0 and B = B0 + (s - 1) B_A, the stationary rule at s^2 gamma (A M A = (gamma / 2)
  Sigma gives A proportional to sqrt(gamma), and B = -M^-1 (c1 + T[A]) with T linear in A), s = s_mkt s_dd.
- s_mkt is derived: the rule at covariance c Sigma is the rule at c gamma, so s_mkt = sqrt(c), with no floor or cap; c is
  the mean over currencies of the forecast variance of a 30-second return over the calibrated one. The forecast is the
  FFF intraday pattern with the scheduled-event dummies (seasonal.py, fitted on the 20 calibration days) times an EWMA of
  squared 30-second returns deflated by the pattern, its half-life the one of 30 s to 1 h with the lowest QLIKE loss of
  5-minute forecasts on those days. The volatility is measured at the covariance's own 30-second frequency: from 100 ms
  returns 1 Apr's realised variance was 82% of the 30-second figure (moves arrive in steps). It depends on market
  prices only, so in the neutral world it is computed before the simulation, causally.
- s_dd and per-currency caps are estimated each month on the calibration days of its first day: a drawdown limit
  (off, or 0.25 to 3 medians of C3's largest daily drawdown), the scale of the risk aversion for the rest of the day
  once the day's P&L falls that far below its peak (1.5 to 8), then caps (off, or 1 to 2 times each currency's largest
  position), chosen by the highest mean daily P&L at the desk's registered risk appetite, 80% internalisation, each
  candidate read at its own gamma for 80% (interpolated in log gamma over the first family's grid). C3's gamma comes
  from the same search. Uncertainty: each grid point's share of 200 bootstrap resamples of the days; choices at a grid
  edge are reported.
- Why not from the model: the rule's closed loop (stationary position covariance from dq/dt = -M A q with the requests'
  jumps) leaves out the hedge's dead zone and the flow's clustering; on 1 Apr it put three stationary SDs of the
  positions at 1.8-7.4 USD m where C3 carried up to 80. And the rule's own objective cannot rank settings: at the gamma
  for 80% its risk charge is ten to thirty times the day's P&L, so it rewards any cut in inventory.
- Checks (`tests/test_overlay.py`, `tests/test_sim2.py`, `tests/test_core2.py`): scaling A by s is the rule at s^2
  gamma and B moves by its A-linear part (against theory.riccati at s^2 gamma); the stationary covariance solves its
  Lyapunov equation; s_mkt is 1 at the calibrated level, 4 after the variance rises sixteenfold, 2 in a scheduled hour at
  twice the volatility, and does not look ahead; the half-life estimate is minutes for drifting volatility and an hour
  for constant; a constant multiplier equals the static rule at the scaled coefficients bit for bit; caps hold at every
  snapshot; an untripped drawdown limit changes nothing; the C++ core matches numba bit for bit with the layer on.

## Impact-aware hedging for every currency at once (`g10desk/impact_lq.py`; the third family, docs/prereg.md)

F6 is per currency, so it carries no cross-currency risk; C6's closed form carries it but needs 2A > k(1 - B0), which
fails. Here arXiv:2601.13421's eq. 11 is carried to nine currencies in the first family's quadratic approximation, the
transient displacements x (bp) joining the positions q in the state: dx = (-rho x + Kt u) dt for a hedge at rate u,
K = diag(kappa), Kt = (1 - theta) K; the desk marks q at the displaced prices, so it earns q'(-rho x + K u) a second.

- With the quote Hamiltonians expanded to second order at each class's adverse-selection shift, V(y) = -y'Py - b'y
  solves the HJB exactly, y = (q, x): P R P + P F + F'P = Q and (P R + F') b = -P Eq (c1 + T[Pqq]), with G = [I; Kt],
  R = G N^-1 G' + Eq Mc Eq', F = rho Ex Ex' - G N^-1 K Eq' / 2 and Q = (gamma / 2) Eq Sigma Eq' + rho (Eq Ex' +
  Ex Eq') / 2 - Eq K N^-1 K Eq' / 4 (Mc and c1 + T are theory.riccati's quote terms). Q is indefinite, because the
  marks gain from the desk's own impact; the solution taken is the stabilising one (scipy's Schur method), whose closed
  loop dy/dt = -(F + R P) y is stable. With K = 0 the q block is the first family's (A, B).
- Discrete hedging: each second the hedge v maximises V(y + G v) - V(y) + (q + v)'K v - v'K v / 2 - v'(N_eta / dt) v
  - psi'|v| = c'v - v'H v - psi'|v|, c = -2 G'P y - G'b + K q (the HJB's execution signal) and H = G'P G + N_eta / dt
  - K / 2, by the first family's coordinate descent. The chunk's own mark (it is marked at the displaced mid but cost
  half that on average) nets the book walk to -kappa v^2 / 2, so the value uses N = eta - kappa dt / 2.
- Quotes: a request's shadow price gains its legs' displacement term 2 v'Pqx x / z; P's displacement block couples
  currencies (off-diagonal entries of Pqx up to 45% of the diagonal on 1 Apr's calibration), so C6's per-currency b0
  cannot carry it.
- Checks (`tests/test_impact_lq.py`, `tests/test_sim2.py`, `tests/test_core2.py`): the expanded HJB's right-hand side
  is constant in y to 1e-8 of its scale at 20 random states; with K = 0 the q block is theory.riccati's; on one
  currency the slopes in q and x match F6's numerical HJB (exact quote Hamiltonians, no spread) within 4.3% at 6 M and
  2.5% at 12 M, where the impact-blind solution is 18-20% off; the hedge is its objective's maximum (against
  Nelder-Mead) and its linear term the HJB's execution signal; in the simulator one fill's hedge is impact_lq.hedge's
  and the next quote carries the displacement term; with K = 0 the rule hedges and quotes as mode 0; the C++ core
  matches numba bit for bit with the rule on.
- On 1 Apr's walk-forward calibration in C6's world the system is solved at the registered gamma and at F6's: residual
  below 1e-9 relative, closed-loop rates from -0.0055 to -0.61 a second at the registered gamma and from -0.00073 to
  -0.11 at F6's, the one-second hedge's H positive definite.

## C5 in full: the fair last look with quote and tolerance chosen together (`g10desk/lastlook_hjb.py`; arXiv:2603.07752)

The first family optimised one tolerance for every last-look tier on calibration days. The paper (v1, Section 3.1)
chooses, for each request, the quote and the symmetric tolerance together from the value function, with rejections
feeding back into flow through a rejection score.

- Request level (eqs. 44-50): a hit request whose latency move Y ~ N(m, nu^2) (sign-adjusted, positive in the desk's
  favour) falls below -eps is rejected at cost J = W(R_rej) - W(R) <= 0, one between -eps and eps is accepted
  on-rate, one above eps is accepted with the excess rebated; the expected increment G(delta, eps; p, J) is closed
  form (eq. 48) and the desk maximises f(delta) G over delta and eps >= 0, f its logistic hit curve (the paper's
  intensity is exponential). The inner optimum in eps is a bisection on dG/deps, the outer a golden section on delta
  (`tests/test_lastlook_hjb.py` checks G against Monte Carlo of the protocol and both optima against brute force).
- Reputation (eqs. 5-6, 20): each last-look tier's score moves to (1 - rho) R on an acceptance and (1 - rho) R + rho
  on a rejection, its flow scales by exp(-rho_g R) (rho = 0.01, rho_g = 0.1, the paper's examples, C5's world). The
  value separates into C3's inventory value and, per tier, W(R): the paper's reduced HJB restricted to R with each
  request at its zero-inventory shadow price, solved as an ergodic problem by policy iteration on 41 points of
  [0, 1] (81 points give the same J to four decimals). A request then carries p = p_inventory + mu +
  (W(R) - W(R_acc)) / z and J = W(R_rej) - W(R). The paper's adiabatic argument (Section 2.3) supports the separation;
  R's dynamics are kept in full.
- Latency marks: per tier and pair, the mean and s.d. of the move over the 100 ms hold of hit last-look requests on
  one probe stream on each calibration day (the multi-currency rule, the fair protocol with no tolerance, so every
  request is accepted and its move is its P&L per unit less its quoted markup); a pair with fewer than 50 requests
  takes its tier's estimate pooled in units of pair volatility. Latency arbitrage's mean move is adverse by about
  0.5 bp in EURUSD and 1.9 bp across pairs; the other tiers' by about 0.01 bp.

## C7 in full: unwinding filtered toxic flow (`g10desk/unwind.py`; arXiv:2407.04510)

The first family's C7 learnt each client's adverse move online and hedged flagged fills at once. F7 runs the paper's
method instead, one currency at a time: the inflow to the desk's position follows dZ = (m + theta) dt + sigma dW,
with toxicity theta an Ornstein-Uhlenbeck deviation (dtheta = a theta dt + d dW', a < 0) that the desk cannot see. The
filter is Theorem 3.1's: the error variance solves dS/dt = 2 a S - S^2 / sigma^2 + d^2 from S_0 = 0, and the
desk uses its stationary value. The rate is the paper's linear-quadratic optimum by certainty equivalence on the
filtered state, nu = g^X q + g^theta thetahat + g^1, from the Riccati system of its cost functional (2.12). The settings
are the desk's: temporary cost eps = 2 eta, its quadratic hedging cost; no transient impact (the neutral world); b = 0,
since the simulated clients do not react to the desk's trading; and a terminal penalty alpha on the position left at a
receding horizon of 600 s, with the gains taken at the horizon's start. `tests/test_unwind.py` reproduces Table 3's
cost (-0.09456 with partial information) by Monte Carlo.

- The inflow of a currency is the desk's position change from client fills, a cross counting in both legs. Its model
  (m, a, d, sigma) is fitted by maximum likelihood: a Kalman filter on per-minute increments of the 20 calibration
  days before each evaluation day, from one probe stream each under the multi-currency rule, each day starting from
  the stationary law.
- In the simulator thetahat decays at K - a between fills, moves by K times each fill's change of the desk's
  position, and drifts by -K m (K the stationary gain). Hedges trade nu every second.
- alpha, F7's free risk parameter, follows the registered internalisation rule (80% on the five days before the
  sample) on a grid from 1e-8 to 10 (amended before any run, docs/prereg.md). C3's quotes are kept, so F7 differs
  from C3 in its hedging only, in C7's world (named clients).
- The Riccati system is integrated backward by RK4 in integrating-factor (Lawson) form. The linear part's exact flow
  carries M, and the substeps are sized to the quadratic part's stiffness alone. Toxicity reverting well within the
  fit's one-minute sampling is white noise and its speed is not identified: the likelihood is flat in a there, and
  the fit can return a very large |a| (18 Jun 2026: -2.6e17 per s for one currency). In that limit g^X and g^1 do not
  depend on a, g^theta falls as 1 / |a| and the stationary gain as d^2 / (2 |a| sigma^2), so the rule hedges on the
  position and the mean inflow alone. `tests/test_unwind.py` checks the gains against an implicit stiff solver.

## C9 in full: the broker's equilibrium hedging (`g10desk/broker.py`; arXiv:2401.05257)

Bergault and Sanchez-Betancourt's broker trades in the lit market at a rate linear in the common signal alpha (or the
informed clients' average speed), their average inventory and its own (eqs. 3.12-3.15), with six coefficient
functions from scalar ODEs (p. 14) that need only the model's constants; `tests/test_broker.py` reproduces the test
vector computed from the printed ODEs with the paper's Section 4 parameters (and the externalisation rate's limit
eta^I / eta^B at T). On the desk, one currency at a time (the model has one asset):

- The broker's constants are the desk's: eta^B its hedging cost, phi^B = gamma sigma^2 / 2, no terminal penalty and
  no permanent impact (the neutral world, as C9). The clients are the informed share of each tier's flow (latency
  arbitrage excluded: its edge is a stale quote, not a signal). They carry no inventory penalty, since the simulated
  informed clients trade fixed sizes on the sign of the move over their horizon; k^alpha is the informed-volume-
  weighted inverse horizon (about 1 / 100 s), and eta^I is set so that the model's informed speed matches the desk's
  informed volume. With these clients the coefficient on their inventory vanishes and the rule is
  nu^B = h^a alpha + h^c q, h^c = -sqrt(phi^B / eta^B) at stationarity.
- The paper's broker sees the mean-field speed exactly; the desk sees a finite, noisy flow, and the rule's
  speed-based form (eq. 3.14) would multiply that noise by an externalisation rate of order 100 (the clients are
  sluggish relative to the desk's hedging cost). The desk therefore uses the signal form (eq. 3.12) with alpha
  estimated by a stationary Kalman-Bucy filter: alpha an Ornstein-Uhlenbeck drift whose variance is that of the move
  over the horizon, observed through the informed-weighted flow, linearised (an informed client's side has mean
  sqrt(2 / pi) alpha sqrt(H) / sigma) with compound-Poisson noise. Between fills the estimate decays at k + K c,
  and each fill moves it by K times its weighted size; on the desk each fill carries little evidence.
- C3's quotes are kept, so F9 differs from C3 in its hedging only.

## C11 in full: PPO with the Hawkes-Structured Network (`g10desk/hsn.py`; arXiv:2610.16524)

The first family's challenger was a cross-entropy search over seven residuals of C3's rule. F11 uses the paper's
method: PPO with the Hawkes-Structured Network, whose features are learnt exponential filters of the order-flow
history (eq. 5: for each channel, p = 2 modes over its last L = 32 arrivals, alpha and beta positive by softplus and
trained end to end), concatenated with the scalar state and fed to a two-hidden-layer MLP whose sigmoid outputs set the
actions; the policy is Gaussian with one learnable log standard deviation, and the value network reads the same
filter. On the desk the channels are the six tiers' buy and sell requests (C = 12). The twelve scalars are the
request's side, the log of its size, its shadow price under C3's rule and its tier's adverse-selection markup (both
over the pair's spread scale), the book's 1-hour risk, the time through the window and the tier (one-hot). Each
request's two actions are residuals of C3's quote for it, of C11's kinds: a markup offset within +-1 bp (EURUSD-spread
units, times the pair's spread scale) and a multiplier within [1/3, 3] of its shadow price (A and B together, as C11's
first residual). The reward between decisions is the desk's P&L less gamma / 2 times the integrated q' Sigma q.

Training is walk-forward per evaluation month, on random windows of the 20 calibration days before it that have their
own calibration and tier estimates (all 20 from May; in April the first days of the lead-in lack a 20-day history).
It uses the paper's settings (clip 0.2, GAE 0.95, discount 0.99, entropy 0.003, value 0.5, Adam 3e-4, 100 updates of
about 1,024 decisions, minibatch 256, gradient clip 0.5) and these, which the paper does not state:
- 10 epochs an update;
- normalised advantages;
- episodes of 2 hours (about 1,050 requests, the nearest to 1,024);
- rewards scaled by 0.01, so that returns are of order one (the inventory P&L between two requests has a standard
  deviation of about 30 bp x USD m);
- one training seed.

The trained policy runs greedy (its mean) on the month's evaluation days. `tests/test_hsn.py` checks that the
simulator's compiled forward pass equals the training network's to rounding, that the initial policy is close to C3's
rule, GAE on a hand case, and that an update moves the policy towards rewarded actions. `tests/test_sim2.py` checks
that zero actions quote as C3's rule bit for bit, that actions move the quote as the scaled rule, and the logged
states, draws and reward parts.

## M8 in full: the Volterra-Riccati rule (`g10desk/vr.py`, `scripts/vr_accuracy.py`; arXiv:2608.02002)

Barzykin's rule (v2, 25 Aug 2026; equation numbers are the paper's) carried to the multi-currency desk. Each tier t
with memory is an exponential Hawkes process (kernel decay beta_t, branching n_t, mean intensity lambar_t, the
desk's beliefs of M2), so its forecast from the desk's tracked memory is r_t(u) = 1 + eps_t exp(-kappa_t u) times its
mean flow, eps_t = lambda_t / lambar_t - 1, kappa_t = beta_t (1 - n_t). The mean Volterra-Riccati system (eqs. 29-31,
the BEGV expansion of the Hamiltonian, here at each class's adverse-selection shift as in C3) becomes
dA/du = A M(u) A - (gamma / 2) Sigma and dB/du = A (c(u) + M(u) B), with M(u) = N^-1 + sum_t r_t(u) M_t and
c(u) = sum_t r_t(u) (c1_t + T_t[A]), integrated backward from where every forecast is back at its mean (there the
stationary solution of the desk model holds). Three levels:

- Pre-request (eq. 32; F8): A and B from the forecast at the start of each 100 ms row.
- State feedback (eq. 42): a request is quoted from the forecast that already includes it, its tier's eps raised by
  n_t beta_t / lambar_t, whether or not the desk wins it.
- Covariance correction (eqs. 38, 44): the value gains half the second functional derivative of the Riccati value
  map against the conditional covariance of the intensity forecast. For a tier, the deviation of its ratio from the
  forecast has Cov(z(u), z(w)) = var(min(u, w)) exp(-kappa |u - w|), var(u) = j^2 lambar ((1 - exp(-2 kappa u)) /
  (2 kappa) + eps (exp(-kappa u) - exp(-2 kappa u)) / kappa), j = n beta / lambar, so the covariance after a request
  (eq. 44's Sigma^{i,+}) follows from eps. Tiers are independent.

Solution. The desk's Riccati flow is stiff (the hedging term relaxes inventory at up to about 0.5 a second) and one
RK4 solve takes about 0.75 s, so it cannot be redone every row. The rule is expanded around the stationary solution
instead, in closed form: A(0) = A_s + sum_t eps_t W_t + sum_ts eps_t eps_s W2_ts and the same for B, the first-order
terms from a Lyapunov equation in the eigenbasis of K = A_s Mbar, the second-order ones from the products of the
first-order flows (each a sum of exponentials). The covariance correction is the expectation of the second-order
response over the forecast noise; each first-order quantity is a linear combination of integrals of the noise
against exponentials, whose second moments are closed form, so no lag grid is needed (the paper discretises the
forecast on 12 lags). The correction is affine in eps and adds to the constant and first-order terms. F8 used the
first-order expansion; F8b (eq. 44) and its eq. 42 comparator carry the second order, the order of the covariance
correction. Checks (`tests/test_vr.py`): at the mean flow the rule is the stationary one; a lasting change reaches the
stationary solution for the scaled flow; the first-order error halves and the second-order error quarters as the
deviation halves; the correction matches antithetic Monte Carlo of the full Riccati flow over sampled forecast curves
(within 4%, z-scores below 2) for a tier at and above its mean. `tests/test_sim2.py` checks that state feedback quotes a
request with the coefficients of the memory that includes it.

On the desk (`results/full/f8b_accuracy.json`, first evaluation day): client flow is 0.3% of M (the trace), the rest is
hedging, so a burst moves A little (all tiers with memory at ten times their mean flow move A by 0.26%), and the
second-order expansion's error against the full flow is 0.02% of that move in A and 0.03% in B, against 1.0% and 1.5%
at first order. The covariance correction is of order 1e-9 of A. Left out: the re-centred expansion and its price term, which are the
reproduction's own extensions and not part of the paper's rule.

## M10 Internal liquidity (`g10desk/internal.py`, `scripts/reproduce_2512_04603.py`)

The model of arXiv:2512.04603, rebuilt from its equations (the authors' code has no
licence and is not used): a dealer quotes a three-size ladder to OTC clients and may take, one unit at a time, a
client's resting sell order on an internal exchange, placed by an iceberg, TWAP or full-amount algorithm, with a
running penalty on the client's unfilled amount. The HJB-QVI (2.7) is solved by explicit Euler backward in time
(step 0.01 s, inventory grid +-30) with the obstacle imposed exactly by one sweep in decreasing inventory: a take
raises inventory by one, so chains of takes resolve without iteration (`tests/test_internal.py` checks the sweep
against Jacobi iteration of the obstacle). Section 4's Monte Carlo runs at the paper's 0.3 s step: the dealer takes
first, then quotes from the resulting state, and each OTC stream trades at most once a step (the paper does not state
its event scheme). Algorithm 1's ask ladder (4.1) is read as a merged ladder: the printed formula for one unit, and
its natural extension for the full-amount order, where the printed sums would give negative block sizes. Sigma is
not stated in the paper, so P&L is kept as its edge plus the integral of q^2 dt, which gives its mean exactly and its
standard deviation for any sigma. The model stands alone; it is not wired into the desk simulation.

## M13 Orders at the 4 pm fix (`g10desk/fix.py`, `scripts/fix_study.py`)

A client's order of N USD m at the WM/R 4 pm London fix, taken as a risk transfer on the real 1-second mids around the
fix (15:00 UTC in British summer time, else 16:00). The fix is the median of the desk's displaced mid over the
five-minute window (15:57:30-16:02:30 London); the desk executes N on a schedule: a TWAP inside the window, a share phi
pre-hedged over the 15 minutes before it (FX Global Code, Principle 11; the policy's limit is phi N), or a TWAP over the
10 minutes after it. Impact is C6's Obizhaeva-Wang displacement (kappa scaled by each currency's half-spread), with the
data's half-spread paid on every trade. The desk's P&L splits exactly into the fix impact the client bears
(N (F - F0), F0 the fix without the desk's trading), the market move from each trade to the fix, and execution cost.
Order sizes and impact parameters are assumptions; the study reports three impact settings (C6's 60-second half-life;
a 10-minute half-life; 30% permanent) and two sizes. The model stands alone; fix orders are not netted against the
desk's other flow.

## M14 Forwards (`g10desk/forwards.py`, `g10desk/data/rates.py`, `scripts/forward_study.py`)

Outright forwards and FX swaps by covered interest parity from the official overnight fixings of nine currencies
(SOFR, ESTR, SONIA, TONA, SARON, the RBA cash rate, CORRA, NOWA, SWESTR, each from its administrator's free public
endpoint) and, for NZD, the RBNZ's official cash rate as the BIS republishes it (WS_CBPOL): a policy rate, not an
overnight fixing, because the RBNZ's own file sits behind a browser check. Each rate compounds daily over the tenor on
its day count (ACT/360 or ACT/365), held flat at the median of the last five fixings, so that a one-day turn (SWESTR
printed -6.03% on 30 Dec 2025) does not move a three-month curve; there is no OIS term curve. The cross-currency basis
is a stated input added to the non-USD rate. Identities hold exactly (`tests/test_forwards.py`): deposits replicate a
forward, a cross is the product of its legs, a contract struck at the parity forward is worth nothing and its spot
hedge is its delta. The study reports the 1M and 3M points through the year, the outright's move for a basis error of
10 and 25 bp, and a corporate forward book (assumed: one 25 USD m forward per pair a day, 1M or 3M, either side, a
2 bp margin) whose spot delta is hedged and whose rate risk is kept: its margin against the daily P&L of rate moves.

## Grid resolution (`desk.set_grid`, `harness ... --grid-ms --lat-ms`)

The simulation runs on a 100 ms grid, last quote carried forward. The free feeds are throttled quote streams, about one
update a second: on 15 Apr and 17 Jun 2026 EURUSD carries 1.1-1.3 ticks a second (median gap 140-210 ms), USDJPY
1.0-1.1, USDSEK 0.8-1.7, and the 100 ms grid hides the 3-6% of EURUSD and USDJPY ticks (10-14% of USDSEK's) that are
overwritten within their 100 ms; a 10 ms grid hides none. A tick-by-tick simulator would add nothing over a 10 ms grid
on these data. The desk's price latency (100 ms, one row) is a model setting, not a limit of the data: latency
arbitrage feeds on it. `desk.set_grid(step_ms, lat_ms, hold_ms)` puts the simulation on a finer grid with every
row-counted setting rescaled (latency and hold in milliseconds, hedging each second, snapshots every 10 s, 30-second
returns); the robustness runs repeat the core comparisons on a 10 ms grid with the 100 ms latency (the grid alone) and
with a 10 ms latency (a faster desk), each with its own statistics cache.

## The micro-price (`g10desk/microprice.py`, `scripts/microprice_study.py`)

Stoikov's micro-price (Quantitative Finance 18(12), 2018, 1959-1966; the method as set out in the author's slides,
Imperial College, Gatheral 60 conference): the limit of expected mid-prices given the top of book's imbalance
I = Qb / (Qb + Qa) (10 buckets) and spread (three states), estimated from consecutive book updates as an absorbing
Markov chain, g1 = (I - Q)^-1 R1 k and G* = sum B^(i-1) g1 with B = (I - Q)^-1 R2, symmetrised (each transition also
counted with the imbalance mirrored and the move negated), which makes G* odd in the imbalance and the sum converge.
Only Dukascopy's feed carries sizes, so the study uses EURUSD's 07:00-21:00 UTC window from April to June 2026
(`scripts/fetch_dukascopy_window.py`, a polite fetch the server throttles to about 20 s an hour of ticks): estimated on
the first half of the days fetched and judged out of sample on the second half against the realised mean mid move at
1, 5 and 10 minutes by state, and against the mid and the size-weighted mid as predictors.
`tests/test_microprice.py` checks that G* vanishes when the imbalance carries no information and recovers the next
move's expectation when it does.

## M2 Client flow (`g10desk/flow.py`, `docs/calibration.md`)

Six tiers: real money, corporates (RFQ), hedge funds, regional banks, retail aggregators (ESP with last look),
latency arbitrage (fires when the market has moved within the desk's price latency and takes the stale side). Hawkes
arrivals simulated through their cluster representation; sizes from tier ladders; informed requests trade in the
direction of the pair's real move over their horizon. Pair weights, tier notional shares and four tiers' hit curves
come from published figures (BIS Triennial 2025; arXiv:2112.02269); the rest are assumptions, listed. One stream is
drawn per seed and shared by every policy (common random numbers).

## Evaluation (`g10desk/harness.py`, `g10desk/analysis.py`, `docs/prereg.md`)

- Sample: every complete trading day from 1 Apr to 30 Jun 2026, 07:00-21:00 UTC; four streams a day.
- Walk-forward calibration from the 20 previous complete days: covariance of 30-second returns, median half-spreads,
  the latency-arbitrage rate, each tier's adverse selection from calibration streams; gamma fixed at 80%
  internalisation on the five days before the sample.
- Statistics: day-level paired differences (streams averaged within a day), two-sided t-tests, Holm's correction over
  every comparison run.
- Robustness: capacity (flow x0.5, x2, x4), informed shares, hit ratios and pair spreads x0.5 and x1.5 (desk
  recalibrated each time), placebos (tiers' estimates shuffled; Poisson arrivals for C8), a secondary set (Jul-23 Oct,
  whole-second stamps).
