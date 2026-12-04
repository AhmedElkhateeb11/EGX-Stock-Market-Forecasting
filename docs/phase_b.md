# Phase B on EGX: meta-labeling, bet sizing, feature importance, audit

Run `run_20261204_2327`, commit `157e2609`, config `113d40b1d2af53c9`, data `30aa6eb73633a4af`. Development period only: prices up to 2023-12-31; the holdout from 2024-01-01 was not loaded.

**Audit: FINAL** (PASS 37); details in the run's `audit.md`.

## What the run says

1. **The rule primary has an edge before any model.** Buying every upward CUSUM event
   (the price has just run up by more than two daily volatilities) wins 54.9% of the
   time, with a mean barrier return of 1.5% per trade before costs. As a portfolio it
   makes 18.6% a year in EGP, Sharpe 0.87, but with a 55% drawdown and about 27 times
   the portfolio traded per year.
2. **The meta-model adds a small, steady edge.** Its AUC is 0.534 (inside each fold,
   free of the pooling bias explained below), and its log loss beats the base rate
   (0.6864 vs 0.6884). That is small, but it ranks trades usefully: the 30% of candidates
   it likes best win 58.7% of the time and earn 2.4% per trade, against 54.9% and 1.5%
   for all of them.
3. **Sizing bets by the meta probability gives the best risk-adjusted portfolio.**
   Sharpe 1.40 (1.21 at 30 bps per side), maximum drawdown 12.3%, against 0.49 and 63%
   for equal-weight buy-and-hold and 0.86 and 28% for the SMA200 filter. It is invested
   only 18% of the time, so its CAGR in EGP (7.9%) is below buy-and-hold (9.8%) while
   its cash earns nothing here (see the caveats).
4. **The regime features matter most; the alphas add little.** Shuffling all regime
   features at once costs the most log loss (MDA t = 3.0), against alphas (t = 2.0) and
   the AFML features (t = 1.6). MDI's top features are almost all regime features
   (EGX30 volatility, trend, drawdown, breadth). The AUC is 0.534 with all 93 alphas,
   0.537 with the 33 from the ADF budget and 0.533 with no alphas.
5. **The ADF budget neither helps nor hurts.** 16 of the 93 alphas are individually
   significant (MDA or SFI t > 2), and 5 of them are in the ADF-33 set: about what a
   random choice of 33 would give (5.7).
6. **The course paper's ML-primary design does poorly without the stacking leak.** With
   the primary fully nested inside each outer fold, the meta-model's AUC is 0.522 and its
   log loss is worse than the base rate (0.761 vs 0.692). The rule primary is the better
   design for a long-only market.
7. **The audit caught three look-aheads or near-misses** before any number was kept:
   - industry groups that depended on which stocks were listed later;
   - ties in ranks that broke differently depending on the panel width;
   - trades on days a stock did not trade.

   All 37 checks pass on the final run.

## Caveats

- **This is a purged cross-validation backtest, not walk-forward.** Each test block is
  predicted by models trained on data from before *and after* it (with purging and an
  embargo). That is the standard AFML evaluation, but the signal could not have been
  traded that way in real time. Phase C repeats everything walk-forward.
- **Cash earns 0%.** EGP deposit and T-bill rates were high (often 10-25%), so
  low-exposure strategies are understated and EGP buy-and-hold looks better than it is in
  real terms. Phase C adds the cash yield and the USD view.
- **Pooled AUC is biased on purged k-fold.** Pooling out-of-sample predictions across
  folds biases AUC below 0.5 on noise: on a synthetic random walk the pooled AUC was 0.43
  and the within-fold AUC 0.49. Both are reported.
- **Survivorship:** the candidates are today's listed stocks.
- **The DSR is optimistic.** It counts 246 trials but estimates the spread of trial
  Sharpe ratios from the strategy's own returns.
- **Exposure can exceed 100%:** buy-and-hold averages 100.5%. A position in a stock
  that does not trade stays frozen while the others are re-weighted.
- **Execution assumptions:** trades at the open, no market impact, and exits after a
  limit-down day assumed at the next trading day's open.

## 1. Meta-labeling

44,965 development events from 165 stocks that were eligible at the time; 22,093 are upward CUSUM events (buy candidates of the rule primary). Out-of-sample probabilities from 5-fold purged CV with nested tuning and isotonic calibration.

| run | proposals | taking all: win rate | meta AUC pooled | meta AUC within fold | log loss (base) | top 30%: win rate | top 30%: mean return | all: mean return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rule + meta, AFML + regime + 93 alphas | 22,093 | 54.9% | 0.532 | 0.534 | 0.6864 (0.6884) | 58.7% | 2.40% | 1.54% |
| rule + meta, AFML + regime + 33 alphas | 22,093 | 54.9% | 0.535 | 0.537 | 0.6865 (0.6884) | 59.6% | 2.54% | 1.54% |
| rule + meta, AFML + regime only | 22,093 | 54.9% | 0.533 | 0.533 | 0.6881 (0.6884) | 58.0% | 2.31% | 1.54% |
| ML primary + nested meta, 93 alphas | 20,546 | 52.8% | 0.507 | 0.522 | 0.7609 (0.6915) | 52.7% | 0.77% | 0.95% |

ML primary alone: AUC 0.536 on the direction of all events; it proposes a buy for 45.7% of them.

## 2. Portfolios (development period, out-of-sample signals)

Equal capital per position (at most 1/20 each, gross exposure at most 100%), trades at the next open, cash earns nothing. Costs 15 bps per side (30 in the stress column). DSR counts 246 trials for the model strategies.

| strategy | CAGR | Sharpe | DSR | max drawdown | exposure | turnover / yr | Sharpe at 30 bps |
|---|---:|---:|---:|---:|---:|---:|---:|
| rule: every candidate | 18.6% | 0.87 | 0.62 | 55.2% | 93% | 26.8 | 0.51 |
| rule + meta filter | 18.0% | 0.85 | 0.60 | 55.6% | 90% | 26.7 | 0.49 |
| rule + meta size | 7.9% | 1.40 | 0.99 | 12.3% | 18% | 3.4 | 1.21 |
| ML primary + meta size | 1.7% | 0.23 | 0.02 | 34.3% | 12% | 1.9 | 0.17 |
| buy & hold (equal weight, eligible) | 9.8% | 0.49 | 0.90 | 63.2% | 101% | 0.9 | 0.48 |
| SMA200 filter (equal weight, eligible) | 10.4% | 0.86 | 0.99 | 28.0% | 47% | 3.8 | 0.77 |

By era (15 bps):

| strategy | era | CAGR | Sharpe | max drawdown |
|---|---|---:|---:|---:|
| rule: every candidate | 2010 - Nov 2016 (before the float) | 5.6% | 0.34 | 55.2% |
| rule + meta filter | 2010 - Nov 2016 (before the float) | 4.2% | 0.29 | 55.6% |
| rule + meta size | 2010 - Nov 2016 (before the float) | 5.5% | 0.87 | 12.3% |
| ML primary + meta size | 2010 - Nov 2016 (before the float) | 2.9% | 0.33 | 20.3% |
| buy & hold (equal weight, eligible) | 2010 - Nov 2016 (before the float) | -0.7% | 0.12 | 52.9% |
| SMA200 filter (equal weight, eligible) | 2010 - Nov 2016 (before the float) | 1.5% | 0.18 | 28.0% |
| rule: every candidate | Nov 2016 - 2021 | 27.2% | 1.34 | 39.7% |
| rule + meta filter | Nov 2016 - 2021 | 27.7% | 1.38 | 36.2% |
| rule + meta size | Nov 2016 - 2021 | 7.8% | 1.75 | 8.3% |
| ML primary + meta size | Nov 2016 - 2021 | -1.8% | -0.15 | 34.3% |
| buy & hold (equal weight, eligible) | Nov 2016 - 2021 | 10.9% | 0.58 | 63.2% |
| SMA200 filter (equal weight, eligible) | Nov 2016 - 2021 | 13.1% | 1.17 | 22.4% |
| rule: every candidate | 2022 - 2023 (devaluations) | 46.6% | 1.99 | 24.3% |
| rule + meta filter | 2022 - 2023 (devaluations) | 46.6% | 1.99 | 24.3% |
| rule + meta size | 2022 - 2023 (devaluations) | 16.7% | 3.03 | 3.2% |
| ML primary + meta size | 2022 - 2023 (devaluations) | 7.0% | 1.93 | 6.7% |
| buy & hold (equal weight, eligible) | 2022 - 2023 (devaluations) | 50.7% | 2.08 | 28.7% |
| SMA200 filter (equal weight, eligible) | 2022 - 2023 (devaluations) | 38.4% | 2.58 | 13.2% |

## 3. Feature importance (main meta task)

MDI: random forest, one random feature per split (in-sample). MDA and SFI: purged CV, weighted log loss (higher = more useful). Clustered MDA shuffles whole groups of correlated features.

By family (MDA, the whole family shuffled at once):

| family | MDA | t |
|---|---:|---:|
| regime | 0.01786 | 3.0 |
| alpha | 0.00856 | 2.0 |
| afml | 0.00484 | 1.6 |

Top 20 features by average rank of MDI, MDA and SFI:

| feature | family | in ADF-33 | MDI rank | MDA rank | SFI rank | MDA t | SFI t |
|---|---|:-:|---:|---:|---:|---:|---:|
| alpha001 | alpha | yes | 2 | 3 | 1 | 1.1 | 1.4 |
| bekker_parkinson_vol | afml |  | 11 | 6 | 3 | 0.9 | 1.2 |
| rsi_14 | afml |  | 19 | 7 | 5 | 2.8 | 0.9 |
| ret_60d | afml |  | 17 | 9 | 8 | 1.1 | 0.7 |
| alpha025 | alpha | yes | 24 | 26 | 6 | 1.2 | 1.4 |
| alpha094 | alpha |  | 22 | 19 | 18 | 1.6 | 1.7 |
| alpha090 | alpha | yes | 12 | 48 | 9 | 0.1 | 0.6 |
| ret_5d | afml |  | 15 | 18 | 36 | 1.8 | 0.6 |
| alpha044 | alpha |  | 30 | 22 | 24 | 1.1 | 1.4 |
| alpha030 | alpha |  | 27 | 52 | 11 | 0.6 | 1.7 |
| alpha026 | alpha |  | 33 | 20 | 37 | 0.8 | 0.6 |
| alpha005 | alpha |  | 37 | 12 | 44 | 1.3 | 0.3 |
| alpha087 | alpha |  | 61 | 32 | 7 | 1.3 | 1.4 |
| alpha036 | alpha |  | 35 | 17 | 50 | 1.1 | 0.2 |
| alpha078 | alpha |  | 47 | 30 | 27 | 0.6 | 0.9 |
| alpha016 | alpha |  | 55 | 23 | 26 | 1.3 | 1.6 |
| alpha018 | alpha |  | 80 | 14 | 14 | 3.8 | 4.8 |
| alpha069 | alpha |  | 31 | 21 | 57 | 1.4 | 0.1 |
| alpha033 | alpha | yes | 44 | 13 | 54 | 2.7 | 0.2 |
| alpha085 | alpha |  | 62 | 11 | 40 | 9.4 | 1.5 |

Clustered MDA (36 clusters), top 8:

| cluster | MDA | t | members |
|---|---:|---:|---|
| C11 | 0.01133 | 3.7 | ret_60d, px_to_sma200, log_value_traded_20d, amihud_illiquidity, mkt_ret_20d, mkt_ret_60d, mkt_px_to_sma200, mkt_drawdown_250 ... (10) |
| C04 | 0.00595 | 1.1 | fx_chg_20d, fx_chg_120d, fx_vol_60d (3) |
| C08 | 0.00502 | 3.0 | alpha001, alpha090 (2) |
| C26 | 0.00374 | 2.1 | bekker_parkinson_vol, alpha012, alpha017, alpha033, alpha034, alpha035 (6) |
| C09 | 0.00156 | 0.4 | vol_ratio_20_50, mkt_vol_20d, mkt_vol_ratio (3) |
| C15 | 0.00102 | 2.2 | alpha003, alpha013, alpha014, alpha015, alpha016, alpha027, alpha040, alpha050 ... (12) |
| C14 | 0.00076 | 2.4 | alpha002, alpha026, alpha044, alpha055 (4) |
| C27 | 0.00065 | 0.6 | fracdiff, alpha008, alpha009, alpha010, alpha018, alpha023, alpha024, alpha025 ... (24) |

Alphas with MDA t > 2 or SFI t > 2: 16 of 93; of these, 5 are in the ADF-33 set (which holds 33 of the 93 usable alphas).
