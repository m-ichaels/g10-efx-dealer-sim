# G10 eFX dealer desk simulation

A simulated electronic FX dealer desk in nine G10 currencies. It prices clients, skews, internalises and hedges on real
public tick data, and runs published dealer market-making models as policies on one harness, against the same clients,
in comparisons registered before they were run.

**The client flow is simulated.** No public client data exists. The mix of pairs and client tiers follows published
figures (BIS Triennial Survey 2025, arXiv:2112.02269), the rest are stated assumptions, and every P&L figure depends on
them.

## What it found

60 trading days (1 April to 30 June 2026), four simulated client streams a day. Each line is a paired difference in
thousand USD a day, plus or minus one standard error. The Hawkes, impact-aware and reinforcement-learning rows are from
a second registered family, with its own Holm correction.

| question | difference | after Holm's correction |
|---|---|---|
| Optimal skew and hedging, against hedging every trade back to back | +666.9 ± 25.6 | better |
| A symmetric 100 ms last look, against none | +137.6 ± 28.1 | better |
| Pricing each client tier's adverse selection, against ignoring it | +30.5 ± 5.0 | better |
| Managing nine currencies as one book, against one at a time | +17.2 ± 8.7 | no detectable difference |
| Quoting from the Hawkes state of client arrivals (Volterra-Riccati), against not | -0.03 ± 0.02 | no detectable difference |
| Impact-aware hedging, solved numerically, against impact-blind | +7.0 ± 1.3 | better |
| Learning each client's toxicity and hedging flagged fills at once, against tier pricing | -25.3 ± 6.0 | worse |
| Reinforcement learning (PPO with a Hawkes-structured network) on top of the optimal rule | -229.6 ± 13.3 | worse |

Most of the value comes from internalising flow with the right skew and from pricing adverse selection. The learned
policies did worse than the closed-form rule they started from. Every comparison, including the ones that failed, is in
[docs/results.md](docs/results.md), and the two-page note is [note/g10_note.pdf](note/g10_note.pdf).

## How it works

The desk's value function is quadratic in its currency positions, following Guéant, Bergault and Barzykin. One matrix
Riccati equation gives the skew, the pricing ladder and the hedging rule, and a logistic hit curve gives each quote in
closed form. An event-driven simulator (numba, with a matching C++ core) replays 100 ms mid prices, quotes the simulated
requests, applies last look and hedges every second. Calibration only uses the 20 days before each trading day.

## Layout

| path | what |
|---|---|
| `g10desk/` | the desk: pricing theory, client flow, simulator, each model, the harness and the statistics |
| `g10desk/data/` | downloaders for the public ticks and overnight rates |
| `cpp/` | the C++ simulator core |
| `scripts/` | studies, acceptance checks and report builders |
| `tests/` | the test suite |
| `docs/` | method, calibration, assumptions, pre-registration, results and questions a desk might ask |
| `results/` | the runs behind every number, and the figures |
| `note/` | the two-page note |
| `dashboard/` | a replay of one trading day |

## Run

```
pip install -e . numba matplotlib pytest
python -m pytest -q
python -m g10desk.data.histdata fetch
python -m g10desk.data.histdata convert
python scripts/run_queue.py
python scripts/build_docs.py --check
```

The tick data is not included. The downloader fetches it from histdata.com, free and with no login. `build_docs.py
--check` confirms that the results page, the questions page and the note match the result files.

## Limits

- Simulated client flow, so the sizes of the effects are only as good as the assumptions in `docs/assumptions.md`.
- A retail venue's spreads stand in for the interbank hedge cost.
- The main comparisons cover one quarter. Later periods and stress days are in the results page.
- The one-hour 99% VaR was exceeded in 2.47% of hours, so the covariance forecast needs work.
