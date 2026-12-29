# Calibration

Every figure below is taken from the source cited beside it (read 1 Nov 2026). Anything else is an assumption and is marked
as one; no headline rests on an assumption alone, and the sensitivity runs (`docs/prereg.md`) move the main ones by
half either way.

## Client flow (M2, `g10desk/flow.py`)

| quantity | value used | source |
|---|---|---|
| pair weights | proportional to global spot turnover by pair, April 2025: EURUSD 577,362; USDJPY 476,759; GBPUSD 189,662; AUDUSD 154,517; USDCAD 140,334; USDCHF 123,365; NZDUSD 43,143; USDNOK 22,459; USDSEK 24,925; EURJPY 38,397; EURGBP 45,422; EURCHF 34,322; EURNOK 14,958; EURSEK 17,158; AUDJPY 18,916 (USD m a day) | BIS Triennial Survey 2025, final data (Data Portal), spot by currency pair |
| GBPJPY weight | equal to AUDJPY's | assumption: the final BIS data give no global GBPJPY figure |
| tier notional shares | real money 26.5%, corporates 8.2%, hedge funds 20.2%, regional banks 39.9%, retail aggregators 5.2%, from spot turnover by counterparty: institutional investors 441,415 plus official sector 26,596; non-financial customers 144,366; hedge funds and proprietary trading firms 356,764; non-reporting banks 703,436; other financial institutions 91,045 (USD m a day) | BIS Triennial Survey 2025, final data, spot by counterparty; the mapping of BIS categories to tiers is an assumption |
| desk size | 1% of customer spot turnover: 17.6 bn USD a day | assumption (a mid-sized dealer) |
| hit curves, real money and regional banks | (alpha, beta) = (-0.3, 5 per bp): markup 0.270 bp at zero inventory, hit ratio 25.9% | arXiv:2112.02269 p. 4, fitted less price-sensitive EURUSD tier |
| hit curves, hedge funds and retail aggregators | (alpha, beta) = (-1.9, 15 per bp): markup 0.130 bp, hit ratio 48.7% | arXiv:2112.02269 p. 4, fitted price-sensitive tier |
| hit curve, corporates | markup 1.5 bp at 50% | assumption |
| markups in other pairs | scaled by the pair's median half-spread relative to EURUSD's | assumption |
| which tiers are informed | corporates not; real money (long horizon) and short-term funds yes; banks yes | Menkhoff, Sarno, Schmeling and Schrimpf (BIS WP 405, Table I: long-term managers 15.43% a year, short-term managers 10.09%, corporates -4.29%, individuals -14.01%); Ranaldo and Somogyi (s/bf WP 2018/20: banks and in many pairs funds informed, corporates not) |
| informed shares and horizons | real money 10% over 300 s, hedge funds 50% over 60 s, regional banks 20% over 300 s, corporates and retail 0 | assumption (the ordering follows the two papers; the sizes do not come from them) |
| Hawkes branching and decay, size ladders, corporates' 60% USD buying | as in `flow.py` | assumption |

## Market and hedging

| quantity | value used | source |
|---|---|---|
| mids and spreads | histdata.com ticks (Dukascopy's feed), offsets measured per week | data, `g10desk/data/histdata.py` |
| hedge half-spread | the venue's half-spread of the moment | data (a retail ECN: wider than primary interbank venues) |
| temporary impact eta | 0.01 (bp x USD m) s / (USD m)^2 for EUR, scaled by spread | assumption |
| transient impact (C6 world) | k = 0.005 bp / M, beta = 1000 a day, no permanent part | arXiv:2601.13421 p. 5, Section 4 example |
| reputation from rejections (C5 world) | rho = 0.01 a request, rho_g = 0.1 | arXiv:2603.07752 p. 8, Section 2.4 example |
| win-ratio gate (C10 world) | G_min 0.1, steepness 60, score memory 0.001 a request; midpoint at 0.8 of the tier's natural hit ratio | arXiv:2607.11328 Table 1 (tier A: midpoint 0.35, just below its tier's own); the 0.8 placement is an assumption |
| risk aversion gamma | set so that the multi-currency rule internalises 80% on calibration days | docs/prereg.md; the 80% follows BIS: spot internalisation ratio 85.7% (UK and US) and 80.4% (Hong Kong and Singapore), Triennial 2025 Graph A1.A |

## Benchmarks the results are set beside (not used as inputs)

- Internalisation horizon: Butz and Oomen (LSE accepted manuscript, Table 1), model-implied for a tier-1 dealer:
  EURUSD 1.39 minutes; USDJPY 2, GBPUSD 3, USDCHF 7, AUDUSD 6, USDCAD 7, NZDUSD 21, USDSEK 16, USDNOK 21 minutes.
- Market-wide spot internalisation 63% (BIS Quarterly Review Dec 2016, Box C); up to 90% for large dealers in major
  pairs (as quoted by Butz and Oomen and BIS Markets Committee Paper 13).
- Last-look rejections: around 1.5% for Australian clients in 2018 (ASIC Report 652). No public hold-time figure was
  found in BIS or GFXC documents.
- Execution algorithms: 10-20% of global spot (BIS Markets Committee Paper 13, 2020).
- Electronic share of spot: 71.3% in 2025 (BIS Quarterly Review Dec 2025, Graph B2.B).
