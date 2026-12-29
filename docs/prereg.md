# Pre-registration: policy comparisons on the full year

Publication note. This file was kept under version control in a private repository, and each section was committed before
the runs it describes; the private history is not published. Edits for publication: personal references are reworded,
and the section registering a later event-time engine, whose results are not reported here, is left out. The
hypotheses, samples, settings and decision rules are as registered.

Written 1 Nov 2026, before any comparison on the year's data has been run. The prototype's results on 28 Oct 2026
(`results/proto`) were exploratory: one market day, chosen before this file existed, and they do not count towards
anything below. Changes to this file after the first comparison run are recorded in a dated section at the end, never
by editing the text above it.

## Sample

- Market: histdata.com ticks for the nine USD pairs, 1 Nov 2025 to 31 Oct 2026, sampled every 100 ms (last quote
  carried forward); crosses priced from their legs. Trading day for simulation: 07:00-21:00 UTC (London open to New
  York close), weekdays with a complete record for all nine pairs (the M0 coverage table decides).
- Calibration window per evaluation day: the 20 previous complete trading days (covariance of 30-second returns,
  pairs' median half-spreads, latency-arbitrage request rates, tier adverse selection from calibration streams).
- Evaluation days: every complete trading day from 3 Aug 2026 to 30 Oct 2026. No day is dropped after the fact; a day
  that fails QC is dropped before any policy runs on it, and listed.
- Client streams: 4 seeds per day, shared by every policy on that day (common random numbers). Flow parameters are the
  prototype's illustrative tiers until M2's calibration is committed; the calibrated set, once committed, replaces
  them for every comparison run after that commit, and the report states which set each result used.
- Stress days (15 Jan 2015, 6-7 Oct 2016, 4-5 Aug 2024, 2-9 Apr 2025) are reported separately and never pooled.

## Comparisons (each a paired difference, policy A minus policy B, per day, averaged over seeds)

| id | A | B | module |
|---|---|---|---|
| C1 | multi-currency optimal | single-currency optimal (diagonal covariance), same gamma | M4 |
| C2 | multi-currency optimal | back-to-back | M3-M5 |
| C3 | multi-currency with tier adverse selection | multi-currency optimal | M7, M9 |
| C4 | C3's policy with symmetric last look (hold 100 ms) | C3's policy without last look | M6 |
| C5 | last-look tolerance optimised (arXiv:2603.07752) | fixed tolerance | M6 |
| C6 | hedging aware of transient impact (arXiv:2601.13421) | temporary impact only | M1, M5 |
| C7 | internalisation on filtered toxicity (arXiv:2407.04510) | C3's policy | M5, M7 |
| C8 | Volterra-Riccati quoting with Hawkes memory (arXiv:2608.02002) | multi-currency optimal | M8 |
| C9 | flow-as-signal skew and hedge (arXiv:2401.05257, 2506.08992) | C3's policy | M9b |
| C10 | hit-ratio targeting with reputation feedback (arXiv:2604.20406, 2607.11328) | multi-currency optimal | M11 |
| C11 | RL challenger (arXiv:2610.16524) | the best control policy among C1-C10 by the primary metric | M12 |

A comparison runs only once both policies exist and pass their module's acceptance tests; a comparison never run is
reported as not run.

## Amendment of 1 Nov 2026, before any comparison on the year's data

The sample above assumed millisecond timestamps throughout. Inspection of the downloaded histdata files on 1 Nov 2026
(before any policy ran on them) found millisecond timestamps for February to June 2026 and whole seconds only from July
2026; the October file ends on 23 Oct 2026. The 100 ms desk latency and last-look hold cannot be resolved on
whole-second data. Therefore:

- Primary evaluation days: every complete trading day from 1 Apr 2026 to 30 Jun 2026 (millisecond timestamps),
  calibration as above on the 20 previous complete trading days.
- Secondary set, reported separately: complete trading days from 1 Jul 2026 to 23 Oct 2026 (whole-second timestamps),
  for every comparison except C4 and C5, which need sub-second prices.
- The month-by-month timestamp resolution is listed in the M0 coverage table; a month earlier than February 2026 with
  whole-second timestamps is treated like July to October.

## Correction of 1 Nov 2026 evening: histdata timestamps

The first run of C1-C4 (commit 4489971) converted histdata's timestamps to UTC by adding five hours, as histdata's
own description and the usual tool assume. The M0 cross-source check then compared histdata with Dukascopy on
17 Jun 2026, 12:00-14:00 UTC: as converted, the mids differed by a median of 2-8 bp and their 1-second returns were
uncorrelated; shifted by one hour they are identical (median difference 0.000 bp, correlation 1.000 in EURUSD, USDJPY
and USDSEK). histdata's stamps are UTC-5 or UTC-4 and switch at weekends, but on no single clock rule (in 2026 the
switch came on 29 March, the European date; in October 2016 the US date applied), so the offset is now measured per
trading week from the data: the week opens and closes at 17:00 New York time, and the gap between that instant and
histdata's raw stamp of the first Sunday tick (or last Friday tick) gives the week's offset, from EURUSD and confirmed
by USDJPY in all 71 weeks downloaded. Read this way histdata equals Dukascopy on 17 Jun 2026 for all nine USD pairs
(median and 99th-percentile difference 0.0 bp, lag 0). Every simulated day from 29 Mar 2026 had been an hour off: the
07:00-21:00 UTC window was in fact 06:00-20:00 UTC, the same for every pair, so each simulated day was internally
consistent but mislabelled. The conversion was corrected, every Parquet file and cache regenerated, and every
comparison run again; the first run's numbers are superseded and are kept only in the git history. Nothing else in
this file changed.

## Amendment of 1 Nov 2026, 18:35 UTC, before any run of C8, C10 or C11

Written after C1-C7 of the primary sample had run and before any C8, C10 or C11 run had started.

- Comparators. C8, C10 and C11 are run against C3's policy (multi-currency with tier adverse selection), on which
  each of the three is built, so that each comparison measures its extension alone; the registered comparators
  (multi-currency optimal for C8 and C10, the best control policy among C1-C10 for C11) would add C3's own effect to
  the extension's. C3's policy earned more than multi-currency optimal in C3, so the change raises the bar for all
  three. The registered comparisons are reported as well, as secondary results outside Holm's correction: C8 and C11
  against multi-currency optimal of the base run (same days and client streams; that C3's policy has the same daily
  P&L in both runs is checked and reported), C10 against multi-currency optimal added to its own run, and C11 against
  the best control policy among C1-C10 that ran in the same world.
- Policies as built. C8's policy is not the Volterra-Riccati rule of arXiv:2608.02002: the desk tracks each tier's
  Hawkes intensity from the requests it sees and uses the quadratic approximation's coefficients at the expected flow
  over the inventory's relaxation time (docs/method.md, M8). C11's challenger is not reinforcement learning
  (arXiv:2610.16524): it is a walk-forward cross-entropy search over seven residuals of C3's policy, trained on
  calibration days only (docs/method.md, M12). Both are reported under these names, and neither result bears on the
  published methods.
- Placebos. The Poisson placebo runs for C8. For C11 it is not run (compute) and is reported as not run.

## Note of 1 Nov 2026, 19:00 UTC, before any run of C9: the policy as built

C9's policy (M9b) is C3's rule that also reads the desk's own fills as a signal: each fill contributes its request's
expected adverse move (C3's tier estimate) to an expected drift of the pair's currencies over the 60-second markout
horizon, and the rule quotes and hedges with B moved by -(A M)^-1 times that drift (docs/method.md, M9b). The
comparator is C3's policy, as registered, and the placebo shuffles the tier estimates across tiers, as registered,
for both policies. Nothing in this note was chosen after seeing a C9 result: no C9 run had been made.

## Second family, opened 1 Nov 2026, 20:18 UTC: the papers' methods in full

Opened after every first-family result had been seen, so that no method is judged on a simplified form. Each
comparison below runs a published method in full where the first family ran a simplified form, against the policy
the first family tested; each is registered here, with its specification, before its run, and Holm's correction runs
within this family (`python -m g10desk.analysis combine2`). The first family's results stand as reported; nothing in
the second family revises them.

- F8, registered 20:18 UTC before its run: the Volterra-Riccati rule of arXiv:2608.02002 for the multi-currency
  desk (docs/method.md, M8 in full: the matrix Riccati flow along each tier's Hawkes forecast, recomputed from the
  desk's tracked memory at every 100 ms row, solved by linear response) against C3's policy, on the primary sample's
  days and client streams, neutral world.
- F8b, registered 20:58 UTC, after F8's result had been seen and before any F8b run: the paper's state-feedback rule
  with its covariance correction (arXiv:2608.02002, eq. 44: each request is quoted from the forecast that includes it,
  and the value carries half the second functional derivative of the Riccati value map against the conditional
  covariance of each tier's intensity forecast, eq. 38) against C3's policy, same days, streams and world. F8 is the
  paper's pre-request level (eq. 32); the paper calls the state-feedback rule its strongest. The response is carried
  to second order in the forecast deviations, the order of the covariance correction, and the correction is in
  closed form for the exponential kernels (docs/method.md, M8 in full). Reported with F8b, outside Holm's correction:
  the state-feedback rule without the correction (eq. 42) against C3's policy, and eq. 44 against eq. 42.
- F1 and F1s, registered 21:21 UTC, after the seasonal forecast's out-of-sample evaluation on the primary sample's days
  (results/full/acceptance_m4_full.json, a test of the forecast, not of any desk) had been seen and before any desk run
  with it; the forecast's design was fixed before that evaluation. The covariance forecast of docs/method.md, M4 in
  full: Corsi's HAR-RV for each currency's daily level, Andersen and Bollerslev's FFF intraday pattern with dummies for
  8:30 and 10:00 New York and the 4 pm London fix, hourly correlations; the desk's coefficients follow the
  time-dependent Riccati equations along it. F1 (C1 in full): the multi-currency rule against the single-currency
  rule (the forecast's diagonal), both under the seasonal forecast at the same gamma. F1s: the seasonal multi-currency
  rule against the first family's multi-currency rule (the pooled forecast). Each rule's gamma is the registered one
  for it (80% internalisation on the five days before the sample, the first family's streams). Neutral world, no tier
  adverse selection (as C1), the primary sample's days and streams.
- F6, registered 22:08 UTC before its run, after a smoke test on the first evaluation day (one stream: the impact-aware
  numerical rule earned 46 bp x USD m more than the blind one, and both internalised about 31% at the first family's
  gamma, against 83% for the first family's blind rule): arXiv:2601.13421's HJB (eq. 11) solved numerically per
  currency with the exact quote and execution Hamiltonians (docs/method.md, C6 in full), the desk quoting from the
  value tables and hedging at the tabulated speeds; aware of the world's transient impact against blind to it (k = 0),
  both pricing the hedge's book-walking cost and C3's tier adverse selection, in C6's impact world, on the primary
  sample's days and streams. Gamma: the registered rule (80% internalisation on the five days before the sample)
  applied to the blind numerical rule, on a grid from 1e-4 to 0.1 (the registered grid starts at 0.003, where this
  rule internalises about 60% on the last of those days); both F6 rules use it. Reported with F6, outside Holm's
  correction: the blind numerical rule against the first family's impact-blind rule at its own gamma, same run.
- F5, registered 22:08 UTC before its run, after a smoke test on the first evaluation day (one stream: 5,943 bp x
  USD m for the rule below against 6,429 for the fixed tolerance): the fair protocol with each last-look request's
  quote and tolerance from arXiv:2603.07752's joint optimum (eqs. 44-50, the desk's logistic hit curves in place of the
  paper's exponential intensity), each last-look tier's reputation value W(R) from the paper's eq. 20 restricted to R
  (policy iteration, requests at their zero-inventory shadow prices), the latency marks' mean and s.d. per tier and
  pair from one probe stream on each calibration day; against the fair protocol at the fixed tolerance (C5's
  comparator), C3's rule underneath, in C5's reputation world, on the primary sample's days and streams.
- F9, registered 23:19 UTC before any run (code at a5b5943): arXiv:2401.05257's broker rule (docs/method.md, C9 in
  full). C3's quotes; each currency hedged every second at the paper's equilibrium speed in its signal form (eq.
  3.12), nu = h^a alphahat + h^c q, the coefficients from the paper's six ODEs (p. 14) over the 14-hour window, one
  asset per currency: the broker's costs eta^B the desk's eta, running penalty phi^B = gamma Sigma_ii / 2, no terminal
  penalty or permanent impact; the clients' abar = phibar = b = 0, k^alpha the informed-volume-weighted inverse
  horizon, eta^I set so that the model's informed speed equals the desk's expected informed volume; alphahat from the
  stationary Kalman-Bucy filter of the informed-weighted client flow. Against C3's rule at the first family's gamma,
  neutral world, the primary sample's days and streams.
- F7, registered 23:19 UTC before any run (code at a5b5943): arXiv:2407.04510's unwinding of filtered toxic flow
  (docs/method.md, C7 in full). C3's quotes; each currency hedged every second at the paper's optimal rate nu = g^X q +
  g^theta thetahat + g^1 (temporary cost 2 eta, b = 0, no transient impact, receding horizon 600 s), thetahat from the
  stationary filter of Theorem 3.1 on the currency's client inflow, whose model is fitted by maximum likelihood on
  per-minute inflows of the 20 calibration days before each evaluation day (one probe stream each, the multi-currency
  rule). The terminal penalty alpha by the registered rule (80% internalisation on the five days before the sample)
  on the grid 1e-5 to 10. Against C3's rule in C7's world (named clients, neutral market), the primary sample's days.
- F11, registered 23:19 UTC before any run (code at a5b5943): PPO with arXiv:2610.16524's Hawkes-Structured Network
  (docs/method.md, C11 in full). At each request the network sets two residuals of C3's quote, a markup offset in
  [-1, 1] EURUSD-spread units times the pair's spread scale and a multiplier in [1/3, 3] of the request's shadow
  price, from the paper's two-mode filter on the last 32 arrivals of each of 12 channels (tier x side) and 12 scalars;
  reward: P&L between decisions less gamma / 2 times the integrated q' Sigma q. PPO with the paper's settings and the
  choices g10desk/hsn.py states (10 epochs, normalised advantages, rewards scaled by 0.01, one 2-hour episode of about
  1,050 decisions per update), seed 11, trained walk-forward per month on random windows of the 20 days before its
  first evaluation day that have their own calibration; run greedy against C3's rule, neutral world, the primary
  sample's days and streams.

- Amendment, 23:31 UTC, before any F7, F9 or F11 run. A smoke test on the first evaluation day, one stream each, was
  run after the registrations above; its numbers are disclosed here.
  - F7: C3 on named clients made 6,834 bp x USD m. The unwind rule made 6,583, 6,130, 3,941, 3,745, 3,743 and 3,743
    at alpha 1e-8, 1e-6, 1e-4, 1e-2, 1 and 10, internalising 99.9%, 94.8%, 65.0%, 60.7%, 60.6% and 60.6%.
  - Two changes to F7, made before any F7 run:
    - The Riccati integration diverged at alpha 1 (stiff at the desk's small temporary cost). It now takes RK4
      substeps sized to the equation's local stiffness: one substep where it was stable, so Table 3's test is
      unchanged, and the closed form of the inventory gain is matched to 1e-9 up to alpha = 100.
    - The rule internalises less than 80% at every alpha of the registered grid, so the registered target could not
      be met. The grid now runs from 1e-8 to 10.
  - F9 (no change): C3 made 6,572 and the broker rule 4,141, internalising -8.7% (its inventory gain sqrt(phi^B /
    eta^B) reverts the position within seconds, and the filtered signal adds trading).
  - F11 (no change): one PPO update on a 2-hour episode (1,040 decisions); the greedy policy after it made 5,698
    against C3's 6,572.

- Amendment, 07:45 UTC on 2 Nov, before any F7 result was read. F7's run (queue 6, from 02:14 UTC) calibrated alpha
  (8.83e-6) and simulated 51 evaluation days by 02:25, then made no progress on 18 Jun. One currency's inflow fit had
  run to a = -2.6e17 per s (d = 2.4e6): toxicity reverting well within the fit's one-minute sampling is white noise,
  the likelihood is flat along that ridge, and Nelder-Mead followed it. The RK4 substeps, sized partly to the linear
  part's rate |a|, then numbered about 1e17 a grid step. The run was stopped at 07:30 UTC. No comparison was computed
  and no F7 P&L was read (the harness log prints days, run counts and times only).
  - The change is numerical; the rule, the estimator and the data are unchanged. The Riccati system is integrated by
    RK4 in integrating-factor (Lawson) form: the linear part's exact flow carries M, so the substeps depend only on
    the quadratic part's stiffness.
  - Checks. Against an implicit stiff solver (Radau, relative tolerance 1e-12) the gains agree to 1e-9 or better on
    the paper's scenario 1 and on the desk's regime (a from 0 to -3.3e4, alpha up to 10). Where the old integration
    finished they agree to 1.4e-12 (the 27 fits of 15-17 Jun and the three other fits with |a| above 50 per s). In
    the white-noise limit g^X and g^1 do not depend on a, and g^theta falls as 1 / |a| (`tests/test_unwind.py`).
  - The stationary filter's variance is computed in the equivalent form d^2 / (sqrt(a^2 + d^2 / sigma^2) - a), free
    of cancellation. On the two fits with |a| near 3.3e4 the old form returned a gain of 0, the new about 5e-41; no
    hedge changes.
  - F7 runs again from the start: alpha recalibrated and every day simulated with the new integration. The cached
    inflow fits are reused unchanged. A smoke test on 18 Jun through the harness made its 8 runs in 17 s, every
    value finite (no P&L read).

Exploratory, outside Holm's correction, registered 23:19 UTC before any run:
- The micro-price (Stoikov, QF 2018; docs/method.md, The micro-price) on Dukascopy's EURUSD top of book in the primary
  sample's window, estimated on the first half of the complete days fetched and evaluated on the second half: the
  adjustment against the realised mean move by state, and the mean squared error of predicting the mid 1, 5 and 10
  minutes ahead by the mid, the size-weighted mid and the micro-price.
- Grid resolution (docs/method.md, Grid resolution): the first family's run on April's evaluation days on a 10 ms
  grid, with the desk's latency at 100 ms (the primary setting) and at 10 ms, against the same days on the 100 ms
  grid.
- The micro-price on the desk, registered 23:43 UTC before any run (`python -m g10desk.harness micro`).
  - The rule: C3's rule quoting each EURUSD request around the micro-price instead of the mid. The shift is G* at the
    book state Dukascopy shows at the desk's reference time (the request's row less the desk's latency), from the
    study above, fitted on the first half of its days.
  - The comparison: against C3's rule on the study's test days (the second half), in the neutral world, on the first
    family's streams. Other pairs are quoted as C3 quotes them.
  - It runs once the EURUSD fetch for the window is complete, after the study is re-run on all its days.
  - A smoke test on 1 April with a stand-in G* table (not the estimate) checked only the plumbing.
- Note, 23:55 UTC: the times in the four entries above were first written from an estimate and are corrected here
  to their commits' times (5eeef94 23:19, 33c8945 23:31, d813179 23:43, all 1 Nov); no run had started.

## Correction of 2 Nov 2026: the timestamp resolution of the primary sample

Found on 2 Nov, after every registered result had been read. The amendment of 1 Nov states millisecond stamps from
February to June 2026 and whole seconds from July. The M0 resolution table (`results/m0/resolution.csv`) shows
millisecond stamps in all nine USD pairs from November 2025, and the switch to whole seconds came on 29 June 2026, not
in July: the primary sample's last two days, 29 and 30 June, have no tick with a nonzero millisecond in any pair, and
every other primary day has at least 99.88% (`scripts/whole_second_days.py`, `results/full/whole_second_days.json`).
- The registered results stand as run, on all 60 days: no day is dropped after the fact.
- Sensitivity, outside the registration: without those two days no Holm verdict changes in either family. The largest
  moves: C1 +19.2 +- 8.8 thousand USD a day (p 0.033) against +17.2 +- 8.7 (p 0.053) on all days, still kept by
  Holm; C4 +134.5 +- 29.0 against +137.6 +- 28.1.
- November 2025 to March 2026 (102 complete trading days) carry millisecond stamps and have served only as
  calibration days; no comparison has been evaluated on them.

## Third family, registered 2 Nov 2026, 11:27 UTC, before any run: the integrated rule

The frontier as one policy, tested on days no comparison has used. The parts were chosen on the
second family's April-June results: the impact-aware hedging F6 found worth +7.0 thousand USD a day within one
currency, carried to every currency at once (`g10desk/impact_lq.py`; docs/method.md, "Impact-aware hedging for every
currency at once"), and the fair last look with quote and tolerance from the HJB (F5, +4.5, not significant). Left
out: flow memory (F8, F8b: no detectable difference) and the seasonal covariance (F1s: none detectable; joining it to
the impact-aware value would need a time-varying solution).

- World: C6's transient impact (kappa0 0.005 bp per USD m for EUR, scaled by each currency's spread; decay 1000 a day;
  no permanent share) and C5's reputation feedback (rho 0.01, rho_g 0.1) together (`harness.WORLD_I`).
- Policies (`harness._i_policy`):
  - C3: the first family's rule (multi-currency, tier adverse selection, symmetric last look at the fixed tolerance).
  - Impact-aware: C3's quoting and last look on the impact-aware value, its shadow prices with the displacement term
    and its one-second hedge (`desk.impact_lq_policy`).
  - Fair last look: F5's rule (the fair protocol, each last-look request's quote and tolerance from arXiv:2603.07752's
    joint optimum with the tiers' reputation values) on C3's rule.
  - Integrated: F5's fair last look on the impact-aware rule.
- Gamma: this document's rule applied to each policy as run, so the four internalise alike: 80% internalisation on
  one calibration stream on each of the 5 trading days before the first evaluation day, in this world, with the
  policy's own adverse selection, interpolated in log gamma on the first family's grid (0.003 to 10;
  `harness.gamma_i`).
- Primary days: every complete trading day from 9 Dec 2025 to 31 Mar 2026, 77 days, all with millisecond stamps and
  none evaluated before. 9 Dec 2025 is the first day with 25 complete trading days before it in the data, so each of
  the 5 gamma days (2-8 Dec 2025) has its own 20-day calibration. Walk-forward calibration on the 20 previous complete
  days; adverse selection and latency marks from probe streams as in the first and second families, in this world;
  4 common client streams a day.
- Comparisons, with Holm's correction over the three at 5%: I1, integrated against C3; I2, impact-aware against C3;
  I3, fair last look against C3. Context, outside Holm's correction: integrated against impact-aware (the last look's
  part) and integrated against fair last look (the hedging's part).
- Secondary, outside Holm's correction: I2 on every complete trading day from 1 Jul to 23 Oct 2026 (80 days, whole-
  second stamps; the first family's secondary set, on which C3 has been run), C3 and the impact-aware rule only (the
  fair last look needs sub-second prices), each at its own gamma from 24-30 Jun 2026.
- A policy whose P&L is not finite on some day makes its comparisons invalid, as C6.
- Seen before this entry, all on days in neither window: the impact-aware rule's development smoke test on 1 Apr 2026
  (two streams); the four policies' plumbing smoke test on 1 Apr 2026 at a fixed gamma (finiteness, internalisation,
  fills, rejects and absent requests; no P&L compared) and `gamma_i` run on a two-point grid on 31 Mar 2026. No
  policy of this family has run on a day of either window.
- Runs: `python -m g10desk.harness i 2025-12-09 2026-03-31 results/full/i-dec-mar` and `python -m g10desk.harness i2
  2026-07-01 2026-10-23 results/full/i-jul-oct --stats-cache results/full/jul-oct/cache`, each followed by `python
  -m g10desk.analysis` on its folder, and `python -m g10desk.analysis combine3 results/full/holm3.json
  results/full/i-dec-mar`.

F7's context, post hoc, not part of any family (written before its run): after F7's result, the same unwind without
its toxicity term (the filtered toxicity's gain set to zero; F7's own inflow fits and terminal penalty), against C3
and against F7, on F7's days, world and streams (`python -m g10desk.harness f7c 2026-04-01 2026-06-30
results/full/f7-context --stats-cache results/full/apr-jun/cache`). It separates the filter's value from hedging each
currency at the paper's rate. C3's and F7's daily P&L there must equal the F7 run's (same streams).

Amendment, 2 Nov 2026, 11:44 UTC, before any day of the primary window ran. The primary run stopped at 11:41 UTC on
its first gamma day, 2 Dec 2025: no day before it has its own 20-day calibration, so the adverse selection and the
latency marks the four policies are priced with do not exist there (an empty sum; no policy ran). The first family's
gamma rule never met this because it runs the rule without adverse selection. The primary window now starts on
10 Dec 2025 (76 days to 31 Mar 2026), the first day whose 5 gamma days (3-9 Dec 2025) each have at least one earlier
day with its own calibration. The stopped run had computed market statistics (kept: they depend on neither gamma nor
window), the probe gamma on 2-8 Dec and the adverse-selection probe sums at it (both deleted and recomputed for the
new window); no result was read (log `results/full/i-dec-mar-stopped.log`). The secondary run and F7's context had
finished before the stop and are unaffected.

## Note of 2 Nov 2026, 11:49 UTC, before any run: the stress days and the third family's risk-return frontier

The stress days of the Sample section were never run. They run now, for the first family's core comparisons:
- Days: 15 Jan 2015; 6 and 7 Oct 2016; 3, 4, 7, 8 and 9 Apr 2025. Listed and not run: 4 Aug 2024 (a Sunday); 5 Aug
  2024, which fails the completeness check (USDJPY has no ticks in the 16, 17 and 20 h UTC hours); 2 Apr 2025, with no
  complete day of its month before it (1 Apr 2025 is not in the data).
- Only the stress months were downloaded, so a day is calibrated on the complete days of its month before it (up to
  20, at least one: 9 for 15 Jan 2015, 3 and 4 for the October days, 1 to 5 for the April days), with tier adverse
  selection from one probe stream on each, at the primary sample's registered gamma (0.0325): the gamma rule needs
  five calibrated days before the first evaluation day.
- C1-C4 from the first family's run (its six policies, 4 common streams a day, the neutral world). C5-C11 are not run:
  their calibrations need days before the month (optimised tolerance and hit-ratio coefficient, memory grids, trained
  residuals, client priors).
- Each day reported on its own and never pooled: the mean over its 4 streams and the SE across them (client flow
  only: one market day); no test across days (`scripts/stress_days.py`, `results/full/stress/`).
- Before the runs, the stress months' clock offsets are checked against Dukascopy (08-10 UTC on 15 Jan 2015, 6 Oct
  2016 and 3 Apr 2025, all nine USD pairs; `scripts/cross_source_check.py`): the cross-source check of M0 covered
  17 Jun 2026 only.

The third family's risk-return frontier, post hoc (after the secondary result: at the registered equal
internalisation the impact-aware rule ran at 4.3 times C3's gamma and carried half its 1-hour risk, so its P&L
difference mixes impact-awareness with a lower-risk operating point):
- C3 and the impact-aware rule at every gamma of the first family's grid (0.003 to 10), on the primary and the
  secondary days, in the family's world and on its streams (`python -m g10desk.harness frontier`).
- Reported: each rule's curve of mean daily P&L against mean 1-hour risk; the impact-aware rule's P&L at C3's risk at
  C3's registered-rule gamma (the curve interpolated in log gamma between the two grid points that bracket that
  risk), with a day-level bootstrap interval (2,000 resamples of days). Context only, outside every family.

## Note of 2 Nov 2026, 15:45 UTC, before any run: the risk layer

The desk had no layer that adjusts its risk to conditions beyond the rule itself. The layer (`g10desk/overlay.py`; sim2.run2's ro_* arguments, the C++ core bit for bit) sets every setting from the rule's own
theory or by walk-forward estimation; none is chosen by hand. Each row A = s A0 and B = B0 + (s - 1) B_A, the stationary
rule at s^2 gamma, with s = s_mkt s_dd, and positions can be capped:
- s_mkt, derived: the rule at covariance c Sigma is the rule at c gamma, so s_mkt = sqrt(c), c the mean over currencies of
  the forecast over the calibrated variance of a 30-second return; no floor, no cap. The forecast, estimated on the 20
  calibration days before each day: the FFF intraday pattern with the scheduled-event dummies (seasonal.fff_fit; P by
  BIC) times an EWMA of squared 30-second returns deflated by it, the half-life the one of 30 s to 1 h with the lowest
  QLIKE loss of 5-minute variance forecasts. Computed causally before the simulation (market prices only, the neutral
  world).
- s_dd and caps, estimated per evaluation month on the calibration days of its first day that have their own
  calibration (one probe stream each, C3 with its walk-forward adverse selection, s_mkt from each day's own forecast):
  the drawdown limit (off, or 0.25 to 3 times the median of C3's largest daily drawdowns at its gamma), the risk-aversion
  scale after it (1.5 to 8, for the rest of the day), then the caps (off, or 1 to 2 times each currency's largest
  position of C3 at its gamma), chosen by the highest mean daily P&L at the desk's registered risk appetite, 80%
  internalisation (BIS spot internalisation; this document's gamma rule): each candidate runs at every gamma of the
  first family's grid and is read at its own gamma for 80%, interpolated in log gamma (`harness.layer_search`).
  Uncertainty: each grid point's share of 200 bootstrap resamples of the days; a choice at a grid edge is reported.
- Gamma: C3 and the layer each at their own gamma for 80% from the same search, so they meet at one risk appetite.
- Two findings of the plumbing smoke tests on 1 Apr 2026 (April is in no window) shaped this, before any run: the
  limits cannot come from the rule's model (its closed loop leaves out the hedge's dead zone and the flow's clustering:
  three stationary SDs of the positions came to 1.8-7.4 USD m where C3 carried up to 80, two daily SDs to 28 thousand
  USD where its daily P&L SD is about 89); and the rule's own objective cannot rank the settings (at the gamma for 80%
  its risk charge, (gamma / 2) times the integral of q' Sigma q dt, is ten to thirty times the day's P&L, so it
  rewards any cut in inventory whatever the P&L). The volatility must be measured at the covariance's 30-second
  frequency: 1 Apr's realised variance from 100 ms returns was 82% of that from 30-second returns. A first grid's choice
  sat at its smallest limit and largest scale, so the grids were widened to the ranges above.
- Policies (`harness.risk_layer_policies`): C3; C3 with the whole layer; and the layer's parts alone (the market
  scaling, the drawdown control, the caps) at the layer's gamma; in the neutral world.
- Primary days: 10 Dec 2025-31 Mar 2026 (76 days), 4 common streams a day (`python -m g10desk.harness r 2025-12-10
  2026-03-31 results/full/r-dec-mar --stats-cache results/full/i-dec-mar/cache`).
- Comparisons, Holm over the three at 5%: R1-R3, the layer minus C3 in daily P&L, the day's largest intraday drawdown
  and its hourly 99% VaR breaches. The layer is better on a measure when Holm rejects and its P&L is higher, or its
  drawdown or breaches lower. Context: each part alone against C3 in P&L and drawdown; the worst day and the mean of
  the worst 5% of day-streams of each policy, with day-level bootstrap intervals; each month's settings with their
  bootstrap shares.
- Stress days (the note above): the same policies on each stress day, on its own, the forecast and the settings from
  the month's earlier days; on 15 Jan 2015 also on Dukascopy's ticks, as context (histdata's USDCHF has no ticks from
  09:32 to 10:32 UTC; Dukascopy's USDCHF moves from 09:30:58 UTC).
- Seen before this entry: the smoke tests on 1 Apr 2026 (finiteness, internalisation, the settings search's numbers
  on March's calibration days). No policy of this note has run on a day of either window or on a stress day.

## Note of 2 Nov 2026, 15:45 UTC, before any run: the remaining robustness runs and the assumptions' sensitivity

The robustness runs of the section below were registered for every comparison but have run for C1-C4 only. They run
now for C5 and C7-C11 (C6 is invalid): capacity x0.5, x2 and x4; informed shares, hit ratios and pair spreads x0.5 and
x1.5; and C7's placebo, its tiers' estimates shuffled. Seen before: every base result, none
of these runs.

The assumed inputs whose effect no run had measured (`docs/assumptions.md`) are moved as context, outside every family,
each run with the registered gamma rule where the input moves the gamma:
- the temporary hedging cost eta x0.5 and x2, and the internalisation target at 85.7% (BIS, UK and US; the 80% follows
  the lower figure, 80.4% for Hong Kong and Singapore), on the core run (C1-C4);
- the transient impact's size and decay rate x0.5 and x2, on I2 (the impact-aware rule against C3, 10 Dec 2025-31 Mar
  2026; its base result is seen first);
- the reputation's memory rho and feedback rho_g x0.5 and x2, on C5;
- the win-ratio gate's midpoint x0.75 and x1.25, on C10.
Reported (`scripts/sensitivity_report.py`, `results/full/sensitivity.json`): each comparison's mean and SE under every
run; a conclusion is robust when its sign holds in all of them. Placebos are reported apart: they must remove the edge.

These and the risk layer's runs are the last on the 100 ms grid.

## Metrics

- Primary: mean daily P&L (USD, simulated flow), paired across days; standard error from the day-level paired
  differences (seeds averaged within a day first).
- Secondary: risk carried (time-average 1-hour standard deviation of the book), P&L standard deviation across days,
  internalisation ratio, hedging cost, markouts by tier at 1 s, 60 s and 300 s, last-look reject rates by tier.

## Decision rule and multiple testing

- A is said to beat B on the primary metric when the paired mean difference is positive and its two-sided p-value
  (t on day-level differences) survives Holm's correction across every comparison actually run, at 5%.
- Every variant tried (parameter settings, gammas, tolerance grids, RL runs) is counted and listed in the results; a
  variant chosen as the best on evaluation days is never reported as a test of that variant.
- Gamma for C1, C2 and C3 is fixed before the run at the value that gives 80% internalisation on the calibration days
  of the first evaluation month, found on calibration days only.

## Robustness, run with every comparison above

- Placebos: Hawkes memory replaced by Poisson arrivals at the same rates (C8 and C11 must lose their edge); tiers
  shuffled across clients (C3, C7 and C9 must lose theirs).
- Capacity: client flow scaled by 0.5, 1, 2 and 4.
- Sensitivity: informed shares, hit ratios and pair spreads each moved by -50% and +50%, the desk recalibrated each
  time; a conclusion is reported as robust only when its sign holds in all six.
