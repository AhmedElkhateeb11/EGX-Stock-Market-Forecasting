# Phase B on EGX: meta-labeling, bet sizing, feature importance, audit

Run `run_20261204_2317`, commit `4fe3b9cb`, config `113d40b1d2af53c9`, data `30aa6eb73633a4af`. Development period only: prices up to 2023-12-31; the holdout from 2024-01-01 was not loaded.

**Audit: FINAL** (PASS 37); details in the run's `audit.md`.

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
| alpha001 | alpha | yes | nan | 3 | 1 | 1.1 | 1.4 |
| bekker_parkinson_vol | afml |  | nan | 6 | 3 | 0.9 | 1.2 |
| rsi_14 | afml |  | nan | 7 | 5 | 2.8 | 0.9 |
| ret_60d | afml |  | nan | 9 | 8 | 1.1 | 0.7 |
| alpha018 | alpha |  | nan | 14 | 14 | 3.8 | 4.8 |
| alpha025 | alpha | yes | nan | 26 | 6 | 1.2 | 1.4 |
| alpha035 | alpha | yes | nan | 16 | 19 | 2.2 | 1.3 |
| alpha094 | alpha |  | nan | 19 | 18 | 1.6 | 1.7 |
| alpha087 | alpha |  | nan | 32 | 7 | 1.3 | 1.4 |
| alpha092 | alpha |  | nan | 10 | 31 | 2.7 | 0.7 |
| alpha065 | alpha |  | nan | 28 | 17 | 1.5 | 2.4 |
| alpha044 | alpha |  | nan | 22 | 24 | 1.1 | 1.4 |
| alpha016 | alpha |  | nan | 23 | 26 | 1.3 | 1.6 |
| alpha085 | alpha |  | nan | 11 | 40 | 9.4 | 1.5 |
| alpha043 | alpha |  | nan | 36 | 16 | 0.8 | 3.1 |
| ret_5d | afml |  | nan | 18 | 36 | 1.8 | 0.6 |
| alpha005 | alpha |  | nan | 12 | 44 | 1.3 | 0.3 |
| alpha026 | alpha |  | nan | 20 | 37 | 0.8 | 0.6 |
| alpha090 | alpha | yes | nan | 48 | 9 | 0.1 | 0.6 |
| alpha078 | alpha |  | nan | 30 | 27 | 0.6 | 0.9 |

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
