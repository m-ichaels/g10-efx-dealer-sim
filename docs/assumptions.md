# Assumptions and their measured effect

Every input of the simulation is one of: data (measured), derived (from a model's own theory), estimated (walk-forward
from data by a stated criterion) or assumed (no public source fixes it). This register lists every assumed input, what
it can move, and the run that measures its effect on the results; an assumption whose effect has not been measured
says so. Sources of the data and estimated inputs: `docs/calibration.md`,
`docs/method.md`. Client flow is simulated throughout: no public client data exists.

## Client flow

| input | value | type | moves | effect measured by | status |
|---|---|---|---|---|---|
| desk size | 1% of BIS customer spot turnover | assumed | every P&L level | capacity runs x0.5, x2, x4 | C1-C4 run (`results/full/robust-capacity-*`); C5, C7-C11 registered, not run |
| informed shares and horizons | real money 10%/300 s, hedge funds 50%/60 s, regional banks 20%/300 s | assumed (ordering from Menkhoff et al., Ranaldo and Somogyi) | adverse selection, C3, C7, C9, F7, F9 | informed x0.5, x1.5 | C1-C4 run; C5, C7-C11 registered, not run |
| hit curves | two fitted tiers of arXiv:2112.02269; corporates 1.5 bp at 50% | data and assumed | volume, spread capture | hit ratios x0.5, x1.5 | C1-C4 run; C5, C7-C11 registered, not run |
| markups in other pairs | scaled by each pair's half-spread | assumed | pairs other than EURUSD | pair spreads x0.5, x1.5 | C1-C4 run; C5, C7-C11 registered, not run |
| Hawkes branching and decay | as in `flow.py` | assumed | flow clustering, C8, F8, F11 | Poisson arrivals (no clustering) | C8 run (`c8-placebo-poisson`); others not measured |
| tier labels | each tier priced with its own estimate | placebo | C3, C7, C9 | tiers shuffled across clients | C3 and C9 run (`robust-placebo`, `c9-placebo`); C7 registered, not run |
| size ladders | as in `flow.py` | assumed | inventory per fill | none | not measured |
| tier mapping of BIS categories | e.g. non-reporting banks to regional banks | assumed | tier mix | none | not measured |
| GBPJPY weight | equal to AUDJPY's | assumed | one cross | none | not measured (a 0.6% weight) |

## Market, hedging and the worlds

| input | value | type | moves | effect measured by | status |
|---|---|---|---|---|---|
| temporary hedging cost eta | 0.01 for EUR, scaled by spread | assumed | every hedging rule, internalisation | none | not measured |
| transient impact | k 0.005 bp per M, decay 1000 a day, no permanent part | arXiv:2601.13421's example values | C6, F6, I1, I2 | none | not measured |
| reputation from rejections | rho 0.01 a request, rho_g 0.1 | arXiv:2603.07752's example values | C5, F5, I1, I3 | none | not measured |
| win-ratio gate midpoint | 0.8 of the tier's natural hit ratio | assumed (the other gate values are arXiv:2607.11328's) | C10 | none | not measured |
| desk latency and last-look hold | 100 ms each | assumed | last look, C4, C5, F5 | the first family on a 10 ms grid, latency 10 and 100 ms (April) | C1-C4 run; the hold not varied |
| the hedge venue | a retail ECN's spreads (histdata, Dukascopy's feed) | data | hedging costs | pair spreads x0.5, x1.5 | C1-C4 run |

## The desk's risk appetite

| input | value | type | moves | effect measured by | status |
|---|---|---|---|---|---|
| internalisation target | 80% | anchored to BIS spot internalisation, 80.4% (Hong Kong and Singapore) to 85.7% (UK and US) | gamma of every comparison | none | not measured: a run at 85.7% would bound it |

## Data

| check | result |
|---|---|
| histdata against Dukascopy | tick for tick on 17 Jun 2026; lag 0 in every pair on 15 Jan 2015, 6 Oct 2016 and 3 Apr 2025 (08-10 UTC); `results/m0/cross_source_*.json` |
| timestamp resolution | millisecond from Nov 2025 to 26 Jun 2026, whole seconds from 29 Jun; without 29-30 Jun no Holm verdict changes (`results/full/whole_second_days.json`) |
| gaps on stress days | 5 Aug 2024 fails the completeness check (USDJPY); histdata's USDCHF has no ticks 09:32-10:32 UTC on 15 Jan 2015 |
