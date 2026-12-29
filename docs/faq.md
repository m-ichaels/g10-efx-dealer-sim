# Questions a desk practitioner is likely to ask

Answered from the results files: `scripts/build_docs.py` writes this page and `--check` confirms it matches them.
**Client flow is simulated**; every P&L figure depends on it.

**1. What is real and what is simulated?**
Market data are real: a year of histdata.com ticks for 16 G10 pairs, equal tick for tick to Dukascopy's after a
per-week clock correction. Client flow is simulated: six tiers with Hawkes arrivals, sizes and logistic hit curves.
The pair mix and tier notional come from the BIS Triennial Survey 2025 and the hit curves from arXiv:2112.02269's
fitted tiers; informed shares, flow memory and the desk's size are assumptions, and the robustness runs move them. No
public client data exists.

**2. How are prices set?**
The desk's value function is quadratic in its nine currency positions. One matrix Riccati equation with a closed form
gives the skew, the pricing ladder and the hedging rule, and a logistic hit curve gives each quote in closed form
(Lambert W). Risk aversion is fixed before the evaluation at the value that internalises 80% of client risk on
calibration days (0.0325); on the primary sample the multi-currency rule internalises 83%.

**3. Does managing the nine currencies as one book pay?**
Against pricing each currency alone at the same risk aversion: no detectable difference (17.2 ± 8.7 thousand USD a day, p 0.053). Risk carried is 57.5 against
61.0 thousand USD (1-hour standard deviation), and the daily P&L standard deviation 96.4 against
105.2 thousand.

**4. Why not hedge every trade back to back?**
Optimal skew and hedging against back-to-back: better by 666.9 ± 25.6 thousand USD a day (p 5e-34, survives Holm's correction). Back-to-back pays the hedge venue's spread on every trade, here a
retail ECN's, and averages -55.8 thousand USD a day against 611.1 for the multi-currency rule.

**5. Does pricing each tier's adverse selection pay?**
Against the same rule without it: better by 30.5 ± 5.0 thousand USD a day (p 1e-07, survives Holm's correction). The tier estimates are walk-forward 60-second markouts; with the estimates
shuffled across tiers (the placebo) the difference is -0.2 ± 4.5 thousand USD a day (p 0.97).

**6. What does last look do?**
A symmetric last look with a 100 ms hold: better by 137.6 ± 28.1 thousand USD a day (p 8e-06, survives Holm's correction). In a world where rejections lower a tier's future flow
(arXiv:2603.07752's example values), a tolerance optimised on calibration days against a fixed one: no detectable difference (-6.5 ± 3.5 thousand USD a day, p 0.07).

**7. Does hedging that knows the desk's own impact help?**
C6 is invalid (diverged). arXiv:2601.13421's stationary rule hedges on -(2A - k(1 - B0)) q - B0 x: buying moves the mid and
raises the mark of the position, so the rule needs the desk's inventory aversion 2A to exceed its own impact net of
decay, k(1 - B0). At the risk aversion fixed for 80% internalisation that fails in every currency on 60 of 60 days
(medians of k(1 - B0) / 2A of 1.6-3.2), the rule adds to positions and the hedge diverges. Dropping the
self-marking term k(1 - B0) q and keeping -B0 x, so that the desk only waits for its own displacement to decay, gives
+1.62 ± 0.60 thousand USD a day (p 0.0091, exploratory, outside Holm's correction) against impact-blind hedging.

**8. Can the desk learn which clients are toxic?**
Online learning of each client's adverse move with a toxicity-gated externalisation: worse by 25.3 ± 6.0 thousand USD a day (p 9e-05). The gate cuts inventory
losses by 22.5 thousand USD a day but pays 41.4 thousand more in hedging, because it hedges a
flagged fill at once. With each client's informed share known (an oracle), toxicity pricing earns
17.3 ± 3.2 thousand USD a day more than C3's tier pricing.

**9. Do flow memory, hit-ratio targeting or a learned policy add anything?**
Quoting from the Hawkes state: no detectable difference (-0.00033 ± 0.00072 thousand USD a day, p 0.65). Hit-ratio targeting under win-ratio feedback: no detectable difference (-0.5 ± 1.3 thousand USD a day, p 0.7). A walk-forward search over
the control rule's residuals: worse by 37.3 ± 11.7 thousand USD a day (p 0.002); each month it raised its value on its six training days by 9-16%
(61 candidates), so the loss on the days it had not seen is overfitting. All three are compared with C3's
policy, on which each is built. The memory rule is a simplified form of arXiv:2608.02002's Volterra-Riccati rule, and
the search is not reinforcement learning; the second family runs both in full (question 12).

**10. How far do the results hold?**
Holm's correction over 10 comparisons. C1, C3 and C4 keep their sign in 9 of 9, 9 of 9 and
9 of 9 of the capacity and sensitivity runs. Counting the reruns under each assumption moved as well
(`results/full/sensitivity.json`: every registered variant of every comparison), the base result's sign holds in
every variant for C1 (12 of 12), C2 (12 of 12), C3 (12 of 12), C4 (12 of 12), C7 (9 of 9) and C11 (9 of 9), and not in every one for C5 (12 of 13), C8 (7 of 9), C9 (1 of 9), C10 (3 of 11) and I2 (2 of 4). The 1-hour 99% VaR of the multi-currency book
is exceeded in
2.47% of 2,880 hours (Kupiec p 2.7e-11), so a normal VaR on this book understates its tails. Limits:
simulated flow, a retail ECN as the hedge venue, one quarter of millisecond data (whole seconds on 29 and 30 June, without which no Holm verdict changes), and in the first family
the simplified memory and learning methods.

**11. How should the desk work a client's order at the 4 pm fix?**
On 60 days of real ticks around the WM/R window, nine currencies and 500 USD m orders (sizes and impact are
assumptions): a TWAP inside the window costs the client 2.27 bp of fix impact, and the desk's P&L on
the order varies with a standard deviation of 0.5 bp. Pre-hedging the whole order over the 15 minutes
before the window cuts the client's cost to 0.26 bp when the desk's impact decays within a minute, at
a P&L standard deviation of 6.4 bp. With a 10-minute half-life the same pre-hedge raises the client's fix
impact from 4.74 to 5.54 bp while the desk gains +1.19 bp: the conduct
risk the FX Global Code addresses. Trading after the window gives the client the fix without the desk's impact and
leaves the desk the risk (3.9 bp standard deviation).

**12. Do the published methods in full change the answers?**
A second family, opened after the first family's results were in, runs each simplified method as published against
the policy the first family tested it against, on the same days with simulated client flow; each comparison was
registered before its run, with Holm's correction over the 9 comparisons of this family.

- Volterra-Riccati quoting along each tier's Hawkes forecast (arXiv:2608.02002, eq. 32) against C3 (F8): no detectable
  difference (-0.027 ± 0.018 thousand USD a day, p 0.12). With the paper's state feedback and covariance correction
  (eq. 44, F8b): no detectable difference (-0.025 ± 0.018 thousand USD a day, p 0.18); outside Holm's correction,
  state feedback alone (eq. 42) against C3 -0.025 ± 0.018 thousand USD a day (p 0.18), the correction alone +6.1e-08 ±
  6.9e-08 thousand USD a day (p 0.38).
- C1 under a seasonal covariance forecast (HAR-RV daily levels, an FFF intraday pattern with event dummies, hourly
  correlations; time-dependent Riccati coefficients; gamma 0.0378), multi-currency against single-currency (F1): no
  detectable difference (16.0 ± 7.1 thousand USD a day, p 0.029). The seasonal multi-currency rule against the first
  family's on the pooled forecast (F1s): no detectable difference (3.4 ± 3.6 thousand USD a day, p 0.35).
- C6 by arXiv:2601.13421's HJB (eq. 11) solved numerically for each currency with the exact quote and execution
  Hamiltonians, gamma 0.00045 (F6): better by 7.0 ± 1.3 thousand USD a day (p 5e-07, survives Holm's correction); the
  blind numerical rule against the first family's impact-blind closed form -64.4 ± 10.0 thousand USD a day (p 2.5e-08)
  (outside Holm's correction).
- C5 with each last-look request's quote and tolerance from arXiv:2603.07752's joint optimum and each tier's
  reputation value (F5): no detectable difference (4.5 ± 2.3 thousand USD a day, p 0.057).
- arXiv:2401.05257's broker rule, hedging on a Kalman-Bucy filter of the informed flow, against C3 (F9): worse by
  207.4 ± 19.3 thousand USD a day (p 2e-15).
- arXiv:2407.04510's optimal unwind of each currency's filtered inflow toxicity (terminal penalty 8.83e-06) against C3
  (F7): worse by 64.0 ± 6.4 thousand USD a day (p 3e-14).
- PPO with arXiv:2610.16524's Hawkes-Structured Network setting two residuals of C3's quote, trained walk-forward,
  against C3 (F11): worse by 229.6 ± 13.3 thousand USD a day (p 1e-24); its mean episode reward (thousand USD) over
  the first and last ten of its 100 updates: 2026-04 -898.8 to -408.7, 2026-05 -865.0 to -101.4, 2026-06 -800.4 to
  -137.6.
- Exploratory, outside Holm's correction: Stoikov's micro-price on Dukascopy's EURUSD top of book, fitted on 32 days
  and tested on the next 33, explains 0.021%, 0.0057% and 0.0043% of the mean squared mid move 1, 5 and 10 minutes
  ahead (the size-weighted mid: -0.013% and 0.0076% at 1 and 10 minutes). Quoting each EURUSD request around it,
  against C3 on the 29 test days with simulated client flow: -0.8 ± 1.1 thousand USD a day (p 0.47). The first
  family's comparisons on 22 of April's evaluation days on a 10 ms grid with simulated client flow, with the desk's
  latency at 100 ms: C2 +743.7 ± 80.8 thousand USD a day (p 8.1e-09), C3 +34.7 ± 9.9 thousand USD a day (p 0.0021), C4
  +231.5 ± 88.1 thousand USD a day (p 0.016); with the desk's latency at 10 ms: C2 +715.2 ± 81.5 thousand USD a day (p
  1.8e-08), C3 +31.0 ± 9.4 thousand USD a day (p 0.0034), C4 +222.6 ± 106.7 thousand USD a day (p 0.049); on the 100
  ms grid: C2 +690.2 ± 62.4 thousand USD a day (p 3.2e-10), C3 +34.4 ± 10.5 thousand USD a day (p 0.0036), C4 +170.6 ±
  70.3 thousand USD a day (p 0.024).

**13. Does putting the frontier rules together pay?**
A third family, registered before its run, joins the two parts the second family found worth most and tests them on
days no comparison had used, with simulated client flow.

- The frontier as one policy (I1): arXiv:2601.13421's impact-aware hedging carried to every currency at once with
  arXiv:2603.07752's fair last look, against C3, on 76 days no comparison had used (10 Dec 2025-31 Mar 2026), in a
  world with the desk's own transient impact and the tiers' reputation feedback, each policy at its own gamma for 80%
  internalisation: no detectable difference (13.9 ± 9.0 thousand USD a day, p 0.13). Impact-aware hedging alone (I2):
  no detectable difference (0.1 ± 7.0 thousand USD a day, p 0.99); the fair last look alone (I3): no detectable
  difference (13.9 ± 5.7 thousand USD a day, p 0.017). Holm's correction over the three.
- Its parts (context): the fair last look on the impact-aware rule +13.8 ± 4.1 thousand USD a day (p 0.0012); impact-
  aware hedging under the fair last look 0.0 ± 6.9 thousand USD a day (p > 0.99). At the same internalisation the
  impact-aware rule ran at gamma 0.235 against C3's 0.0618 and carried 25.3 thousand USD of 1-hour risk against 46.0.
  On the secondary days (1 Jul-23 Oct 2026, whole-second stamps, outside Holm's correction) I2 is -26.0 ± 5.3 thousand
  USD a day (p 4.5e-06).
- The risk-return frontier (post hoc, context): at C3's 1-hour risk the impact-aware rule earns 15.8 thousand USD a
  day less than C3 on the primary days (95% bootstrap interval of the difference -27.5 to -4.4) and 15.7 thousand USD
  a day less than C3 on the secondary (-23.0 to -8.2). C3's own P&L is highest at gamma 0.3 on the primary days (493.9
  thousand USD a day at 24.4 thousand of risk, against 482.0 at 46.0 at its registered gamma 0.0618), but at gamma
  0.003 (the grid's edge) on the secondary days (580.7 against 568.3 at gamma 0.0764): the P&L-best risk aversion is
  not stable across the two samples.

**14. Does the desk adjust its risk to conditions, as Virtu's risk framework is said to?**
Not in the first three families beyond the rule itself; a risk layer was added and registered before its run.

- A layer over C3 (registered before its run): the rule's risk aversion scaled with the market's variance forecast,
  raised after a drawdown for the rest of the day, positions capped; each setting from the rule's theory or estimated
  walk-forward. On 76 days (10 Dec 2025-31 Mar 2026), each at its own gamma for 80% internalisation, the layer against
  C3: daily P&L (R1) +12.0 ± 6.9 thousand USD a day (p 0.085, no detectable difference); the day's largest drawdown
  (R2) lower by 29.4 ± 7.1 thousand USD (p 9.3e-05, survives Holm's correction); hourly 99% VaR breaches (R3) +0.020 ±
  0.035 a day (p 0.57, no detectable difference).
- Its parts alone (context, P&L then the day's largest drawdown, thousand USD): the market scaling -13.2 ± 11.4 (p
  0.25), +114.6 ± 18.7 (p 4.1e-08); the drawdown control +3.9 ± 4.1 (p 0.34), -15.1 ± 3.6 (p 7.1e-05); the caps -16.2
  ± 10.9 (p 0.14), +135.8 ± 17.7 (p 4.7e-11). Of the parts alone only the drawdown control lowers the drawdown; the
  scaling and the caps raise it.

**15. What happens on the days that break desks?**

- The first family's core comparisons on 8 stress days, each on its own (4 client streams, the SE across them; gamma
  0.0325, each day calibrated on its month's earlier days). The SNB's removal of the EUR/CHF floor (15 Jan 2015): last
  look against none (C4) +40,387.5 ± 1,438.2 thousand USD, optimal skew and hedging against back-to-back (C2) +576.8 ±
  3,643.8; the risk layer against C3 on Dukascopy's ticks -915.5 ± 1,458.0 in P&L and -5,738.6 ± 1,033.0 in the day's
  largest drawdown (on histdata's, which miss an hour of USDCHF, -3,764.8 ± 2,748.5 in P&L and -111.0 ± 1,221.0 in the
  day's largest drawdown).
- The 5 trading days after the US tariff announcement of 2 April 2025: C4 +988 to +9,070 thousand USD a day, C2 +986
  to +3,597, the layer against C3 -47 to +143. The day after the sterling flash crash (7 Oct 2016): C4 +3,638.2 ±
  208.3. The last look is the largest of the four comparisons on 7 of the 8 days (not on 3 April 2025).
