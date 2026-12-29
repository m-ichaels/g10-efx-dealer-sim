# Results in full

A research simulation of a G10 electronic FX dealer desk: client tiers, pricing and skew, multi-currency risk,
internalisation and hedging, last look and analytics, on a year of public tick data with simulated client flow, and
the current dealer market-making results compared as policies on one harness.

**Client flow is simulated.** No public client data exists: pair mix, tier mix and hit curves come from published
figures (BIS Triennial 2025; arXiv:2112.02269), the rest are stated assumptions, and every P&L figure depends on them.

## Results (1 Apr - 30 Jun 2026, 60 days, 4 common client streams a day)

- Multi-currency risk against pricing each currency alone: no detectable difference (17.2 ± 8.7 thousand USD a day, p 0.053); risk carried 57.5 against 61.0
  thousand USD (1-hour SD), daily P&L SD 96.4 against 105.2.
- Optimal skew and hedging against back-to-back: better by 666.9 ± 25.6 thousand USD a day (p 5e-34, survives Holm's correction).
- Pricing each tier's adverse selection: better by 30.5 ± 5.0 thousand USD a day (p 1e-07, survives Holm's correction). Last look (100 ms, symmetric): better by 137.6 ± 28.1 thousand USD a day (p 8e-06, survives Holm's correction).
- Last-look tolerance optimised under reputation feedback: no detectable difference (-6.5 ± 3.5 thousand USD a day, p 0.07). Hedging aware of the desk's own transient impact:
  invalid: the policy's P&L is not finite on 60 of 60 days; arXiv:2601.13421's stationary rule needs 2A > k(1 - B0), which fails in every currency on 60 of 60 days at the pre-registered gamma; without its self-marking term, keeping the decay of the desk's own displacement: +1.62 ± 0.60 thousand USD a day (p 0.0091, exploratory, outside Holm's correction). Client
  toxicity learnt online with gated externalisation: worse by 25.3 ± 6.0 thousand USD a day (p 9e-05).
- Quoting from the Hawkes state: no detectable difference (-0.00033 ± 0.00072 thousand USD a day, p 0.65). Hit-ratio targeting under win-ratio feedback: no detectable difference (-0.5 ± 1.3 thousand USD a day, p 0.7). Learning challenger: worse by 37.3 ± 11.7 thousand USD a day (p 0.002)
  (it raised its value on its six training days a month by 9-16%: overfitting).
  These three are compared with C3's policy, on which each is built; against multi-currency optimal, the registered
  comparator (outside Holm's correction): C8 30.5 ± 5.0 thousand USD a day (p 1.1e-07), C10 27.0 ± 4.6 thousand USD a day (p 2.1e-07), C11 -6.7 ± 13.4 thousand USD a day (p 0.62).
- The desk's own fills read as a drift signal (C9): no detectable difference (-0.1 ± 1.1 thousand USD a day, p 0.91).
- Holm's correction over 10 comparisons; pre-registered in docs/prereg.md before any run, with the
  amendments recorded there.
- Exploratory, outside Holm's correction: in a world where hedge funds read the desk's skew, showing them a flat ladder
  (M9): -2.8 ± 6.5 thousand USD a day (p 0.66, exploratory). Orders at the 4 pm WM/R fix (M13, 60 days, nine currencies, 500 USD m orders, impact assumed):
  executing inside the window costs the client 2.27 bp of fix impact; pre-hedging all of it over the
  15 minutes before cuts that to 0.26 bp when the desk's impact decays within a minute, but raises the
  desk's P&L standard deviation from 0.5 to 6.4 bp; with a 10-minute half-life the same
  pre-hedge raises the client's fix impact from 4.74 to 5.54 bp while the desk gains
  +1.19 bp, so pre-hedging serves the client only where the impact decays before the window.

## Second family: the papers' methods in full

Opened after the first family's results were in, so that no method is judged on a simplified form: each method above that ran
in a simplified form runs here as published, against the policy the first family tested it against, on the same days
with simulated client flow, each registered in docs/prereg.md before its run, with Holm's correction over the 9
comparisons of this family. The first family's results stand.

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

## Third family: the integrated rule

Registered before its run (docs/prereg.md), with simulated client flow:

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

## The risk layer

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

## Stress days

- The first family's core comparisons on 8 stress days, each on its own (4 client streams, the SE across them; gamma
  0.0325, each day calibrated on its month's earlier days). The SNB's removal of the EUR/CHF floor (15 Jan 2015): last
  look against none (C4) +40,387.5 ± 1,438.2 thousand USD, optimal skew and hedging against back-to-back (C2) +576.8 ±
  3,643.8; the risk layer against C3 on Dukascopy's ticks -915.5 ± 1,458.0 in P&L and -5,738.6 ± 1,033.0 in the day's
  largest drawdown (on histdata's, which miss an hour of USDCHF, -3,764.8 ± 2,748.5 in P&L and -111.0 ± 1,221.0 in the
  day's largest drawdown).
- The 5 trading days after the US tariff announcement of 2 April 2025: C4 +988 to +9,070 thousand USD a day, C2 +986
  to +3,597, the layer against C3 -47 to +143. The day after the sterling flash crash (7 Oct 2016): C4 +3,638.2 ±
  208.3. The last look is the largest of the four comparisons on 7 of the 8 days (not on 3 April 2025).

## How it works

The desk's value function is quadratic in its nine currency positions (the approximation of Gueant, Bergault et al.
and Barzykin, Bergault and Gueant): one matrix Riccati equation with a closed-form solution gives the skew, the
pricing ladder and the hedging rule, and a logistic hit curve gives each quote in closed form (Lambert W). An
event-driven simulator (numba, with a bit-identical C++ core) replays real 100 ms mids, quotes simulated requests,
applies last look and hedges every second. Calibration is walk-forward on the 20 previous days; gamma is set for 80%
internalisation (0.0325). Details: docs/method.md; figures and tables: results/full/report.

## Checks

The closed-form quote matches a grid search; the Riccati solution solves the HJB exactly and reduces to
arXiv:2601.13421's one-currency closed form; arXiv:2112.02269's EURUSD example is reproduced (top-of-book spreads
0.545 and 0.264 bp against the printed 0.55 and 0.26; turnover 9.8 bn EUR a day against about 10);
arXiv:2512.04603's execution boundaries (Fig. 3) are rebuilt from the paper's equations, 82 of 82 within one
inventory unit and 77 exact; P&L attribution reconciles with a cash ledger to 1e-10; histdata equals Dukascopy
tick for tick after the per-week clock correction.

Out-of-sample evaluations, reported as they came out: the covariance forecast (30-second returns over the 20 previous
days) overstates the next day's realised variance (realised over forecast 0.84 for an equal-weight book) and
barely tracks its changes from day to day (Mincer-Zarnowitz slope 0.16 ± 0.11); the hourly 99% VaR is
exceeded in 2.47% of hours (Kupiec p 2.7e-11). The second family's seasonal forecast (HAR-RV, FFF, hourly
correlations) tracks the changes better for the same book: slope 0.30 ± 0.16 from day to day against
0.16 ± 0.11 for the pooled forecast, and 0.52 ± 0.08 from hour to hour against 0.16 ± 0.07.
The desk's EUR inventory takes 41.8 minutes to decay to
1/e, against Butz and Oomen's 1.39 minutes for a tier-1 dealer with 6.6% of the market; this desk is set at 1%, so
offsetting flow arrives about seven times more slowly. Online toxicity learning ranks clients by their true informed
share with an AUC of 0.80.

## Limits

Simulated flow; a retail ECN's spreads as the hedge venue; one quarter of evaluation days; in the first family the
memory-aware rule and the learning challenger are simplified forms of the papers' methods, which the second family runs
in full (docs/method.md).

## Run

`python -m pytest -q`; `python scripts/run_queue.py` (data must be converted first:
`python -m g10desk.data.histdata fetch` then `convert`); `python scripts/full_report.py`;
`python dashboard/panel_app.py --day 2026-06-17`.
