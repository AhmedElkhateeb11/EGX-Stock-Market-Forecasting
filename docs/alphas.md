# The 101 Formulaic Alphas on EGX

Source: Z. Kakushadze, *101 Formulaic Alphas*, Wilmott 2016(84), arXiv:1601.00991. The formulas
are WorldQuant's; this file does not reproduce them. Code: `src/egxml/alphas/`.

## How the paper's inputs were mapped to EGX

| Paper | Here | Why |
|---|---|---|
| vwap | (high + low + close) / 3 | no intraday data for EGX |
| adv{d} | mean daily value traded (EGP) over d days | the paper's definition |
| adv{d} set against volume (alphas 7, 17, 21, 39, 43, 47, 100) | mean daily **shares** traded | volume / adv20 is meant as relative volume; EGP over shares would make it 1 / price |
| cap | not available | only today's market cap is known, so **alpha 56 is skipped** |
| IndClass sector / industry | TradingView sector / industry | industry groups with < 3 stocks fall back to their sector, sectors with < 3 stocks to "Other" |
| IndClass subindustry | = industry | TradingView has no finer level |
| non-integer window d | floor(d) | the paper's rule |
| `a ? b : c`, `(x < y)` used as a number | NaN-aware: unknown condition gives NaN; true/false = 1/0 | |
| `x < a \|\| x == a` (alphas 21, 24) | `x <= a` | same truth table |
| min/max(x, d) with integer d | ts_min / ts_max | the paper's definition |
| correlation on a window where one input is constant | 0 | undefined otherwise; ranks of price levels are often flat for weeks |
| days a stock did not trade | no-trade bar: price = previous close, volume = 0, at most 5 days per gap, forward only | otherwise one missing day blanks every long window |

Every alpha is tested for look-ahead: changing all prices after a date never changes an
alpha value up to that date (`tests/test_alpha_formulas.py`).

## Selection funnel (development period only)

Universe: 167 EGX stocks that pass the liquidity and quality screen. Alphas are
computed from 2008-01-01; events from 2010-01-01 whose label ends before the
holdout (2024-01-01): 77,579 of 111,858 events. The
holdout was not read.

| Stage | Rule | Alphas removed |
|---|---|---|
| 0 | input not available | 1 |
| 1 | more than 40% missing on events | 0 |
| 2 | constant | 0 |
| 3 | \|Spearman rho\| > 0.85 with another alpha: keep the more stationary | 7 |
| 4 | keep the 33 most stationary (most negative median ADF statistic) | 60 |
| | **selected** | **33** |

Note on stage 4: the course paper ranked by ADF p-value, but here 99 of 100 alphas have
p ~ 0, so a p-value ranking is all ties and the "top 33" would be the first 33 by name. The
ADF statistic keeps the same idea without ties. Stationarity does not measure usefulness:
the mean |IC t-stat| is 1.94 for the alphas kept and 1.87 for the alphas cut. Usefulness is
judged later inside the purged cross-validation (MDA / SFI feature importance).

IC = mean cross-sectional rank correlation between the alpha and the next
10-day return, development period, every 10th day (non-overlapping), t-stat in brackets.
Descriptive only: it was not used to select anything. Today's listed stocks only
(survivorship bias), before costs.

## Per alpha

|   alpha | vwap proxy   | adv (EGP)   | adv (shares)   | industry neutral   | condition   | fractional window   | missing on events   |   ADF stat | funnel      | detail                                                                   | IC (t)        |
|--------:|:-------------|:------------|:---------------|:-------------------|:------------|:--------------------|:--------------------|-----------:|:------------|:-------------------------------------------------------------------------|:--------------|
|       1 |              |             |                |                    | x           |                     | 0.6%                |      -28.4 | selected    |                                                                          | -0.002 (-0.3) |
|       2 |              |             |                |                    |             |                     | 15.2%               |      -15.6 | ADF budget  | ADF stat=-15.6 outside top 33                                            | +0.020 (+3.3) |
|       3 |              |             |                |                    |             |                     | 0.3%                |      -18.1 | ADF budget  | ADF stat=-18.1 outside top 33                                            | +0.014 (+2.8) |
|       4 |              |             |                |                    |             |                     | 0.3%                |      -23   | ADF budget  | ADF stat=-23.0 outside top 33                                            | +0.000 (+0.1) |
|       5 | x            |             |                |                    |             |                     | 0.3%                |      -23   | ADF budget  | ADF stat=-23.0 outside top 33                                            | +0.021 (+3.2) |
|       6 |              |             |                |                    |             |                     | 0.3%                |      -18.8 | redundant   | \|rho\|=0.91 with alpha014                                               | +0.009 (+1.4) |
|       7 |              |             | x              |                    | x           |                     | 1.2%                |      -28.6 | selected    |                                                                          | -0.001 (-0.2) |
|       8 |              |             |                |                    |             |                     | 0.4%                |      -20.9 | ADF budget  | ADF stat=-20.9 outside top 33                                            | +0.005 (+0.8) |
|       9 |              |             |                |                    | x           |                     | 0.2%                |      -38.6 | selected    |                                                                          | -0.011 (-1.8) |
|      10 |              |             |                |                    | x           |                     | 0.2%                |      -43   | selected    |                                                                          | -0.011 (-1.8) |
|      11 | x            |             |                |                    |             |                     | 0.2%                |      -30.3 | selected    |                                                                          | +0.028 (+4.5) |
|      12 |              |             |                |                    |             |                     | 0.1%                |      -38.1 | redundant   | \|rho\|=0.91 with alpha045                                               | -0.001 (-0.1) |
|      13 |              |             |                |                    |             |                     | 0.2%                |      -25.9 | ADF budget  | ADF stat=-25.9 outside top 33                                            | +0.012 (+2.3) |
|      14 |              |             |                |                    |             |                     | 0.3%                |      -21.8 | ADF budget  | ADF stat=-21.8 outside top 33                                            | +0.002 (+0.3) |
|      15 |              |             |                |                    |             |                     | 0.2%                |      -31.7 | selected    |                                                                          | +0.012 (+2.4) |
|      16 |              |             |                |                    |             |                     | 0.2%                |      -25.6 | ADF budget  | ADF stat=-25.6 outside top 33                                            | +0.009 (+1.9) |
|      17 |              |             | x              |                    |             |                     | 0.8%                |      -34   | selected    |                                                                          | -0.022 (-3.2) |
|      18 |              |             |                |                    |             |                     | 0.3%                |      -18.3 | ADF budget  | ADF stat=-18.3 outside top 33                                            | +0.003 (+0.4) |
|      19 |              |             |                |                    |             |                     | 7.4%                |      -17.8 | ADF budget  | ADF stat=-17.8 outside top 33                                            | +0.010 (+1.4) |
|      20 |              |             |                |                    |             |                     | 0.1%                |      -29.4 | selected    |                                                                          | +0.001 (+0.1) |
|      21 |              |             | x              |                    | x           |                     | 0.5%                |      -29.4 | selected    |                                                                          | +0.012 (+1.8) |
|      22 |              |             |                |                    |             |                     | 0.6%                |      -29.8 | selected    |                                                                          | +0.008 (+1.3) |
|      23 |              |             |                |                    | x           |                     | 0.6%                |      -38   | selected    |                                                                          | -0.011 (-1.9) |
|      24 |              |             |                |                    | x           |                     | 5.9%                |       -9.6 | ADF budget  | ADF stat=-9.6 outside top 33                                             | +0.021 (+3.0) |
|      25 | x            | x           |                |                    |             |                     | 0.6%                |      -38.8 | selected    |                                                                          | -0.023 (-3.1) |
|      26 |              |             |                |                    |             |                     | 0.4%                |      -19.8 | ADF budget  | ADF stat=-19.8 outside top 33                                            | +0.017 (+2.6) |
|      27 | x            |             |                |                    | x           |                     | 0.3%                |      -24.6 | ADF budget  | ADF stat=-24.6 outside top 33                                            | +0.021 (+4.1) |
|      28 |              | x           |                |                    |             |                     | 0.7%                |      -27.2 | selected    |                                                                          | +0.000 (+0.1) |
|      29 |              |             |                |                    |             |                     | 0.4%                |      -24   | ADF budget  | ADF stat=-24.0 outside top 33                                            | +0.012 (+1.6) |
|      30 |              |             |                |                    |             |                     | 0.6%                |      -23.8 | ADF budget  | ADF stat=-23.8 outside top 33                                            | -0.005 (-0.7) |
|      31 |              | x           |                |                    |             |                     | 0.8%                |      -18.3 | ADF budget  | ADF stat=-18.3 outside top 33                                            | +0.000 (+0.0) |
|      32 | x            |             |                |                    |             |                     | 6.9%                |       -3.8 | ADF budget  | ADF stat=-3.8 outside top 33                                             | +0.020 (+2.7) |
|      33 |              |             |                |                    |             |                     | 0.0%                |      -36   | selected    |                                                                          | -0.023 (-2.8) |
|      34 |              |             |                |                    |             |                     | 0.3%                |      -38.2 | selected    |                                                                          | -0.006 (-0.9) |
|      35 |              |             |                |                    |             |                     | 0.9%                |      -27.4 | selected    |                                                                          | +0.001 (+0.2) |
|      36 | x            | x           |                |                    |             |                     | 5.9%                |      -16.4 | ADF budget  | ADF stat=-16.4 outside top 33                                            | +0.013 (+2.2) |
|      37 |              |             |                |                    |             |                     | 5.9%                |      -16.8 | ADF budget  | ADF stat=-16.8 outside top 33                                            | -0.014 (-1.9) |
|      38 |              |             |                |                    |             |                     | 0.3%                |      -27.6 | redundant   | \|rho\|=0.93 with alpha033                                               | -0.013 (-1.6) |
|      39 |              |             | x              |                    |             |                     | 7.5%                |      -15.1 | ADF budget  | ADF stat=-15.1 outside top 33                                            | +0.009 (+1.2) |
|      40 |              |             |                |                    |             |                     | 0.3%                |      -16.7 | ADF budget  | ADF stat=-16.7 outside top 33                                            | +0.024 (+3.7) |
|      41 | x            |             |                |                    |             |                     | 0.0%                |      -33.4 | selected    |                                                                          | +0.019 (+3.3) |
|      42 | x            |             |                |                    |             |                     | 0.0%                |      -28.8 | selected    |                                                                          | +0.016 (+2.0) |
|      43 |              |             | x              |                    |             |                     | 1.2%                |      -25.1 | ADF budget  | ADF stat=-25.1 outside top 33                                            | +0.009 (+1.4) |
|      44 |              |             |                |                    |             |                     | 0.2%                |      -25.7 | ADF budget  | ADF stat=-25.7 outside top 33                                            | +0.016 (+2.8) |
|      45 |              |             |                |                    |             |                     | 0.8%                |      -39.1 | selected    |                                                                          | -0.002 (-0.4) |
|      46 |              |             |                |                    | x           |                     | 0.3%                |      -19.3 | ADF budget  | ADF stat=-19.3 outside top 33                                            | +0.002 (+0.2) |
|      47 | x            |             | x              |                    |             |                     | 0.6%                |      -25.4 | ADF budget  | ADF stat=-25.4 outside top 33                                            | +0.013 (+1.6) |
|      48 |              |             |                | x                  |             |                     | 7.4%                |      -30.8 | selected    |                                                                          | +0.031 (+4.1) |
|      49 |              |             |                |                    | x           |                     | 0.4%                |      -25.1 | ADF budget  | ADF stat=-25.1 outside top 33                                            | -0.016 (-2.3) |
|      50 | x            |             |                |                    |             |                     | 0.3%                |      -18.7 | ADF budget  | ADF stat=-18.7 outside top 33                                            | +0.012 (+2.3) |
|      51 |              |             |                |                    | x           |                     | 0.4%                |      -22.3 | redundant   | \|rho\|=0.94 with alpha049                                               | -0.014 (-2.1) |
|      52 |              |             |                |                    |             |                     | 7.1%                |      -16.6 | ADF budget  | ADF stat=-16.6 outside top 33                                            | +0.002 (+0.3) |
|      53 |              |             |                |                    |             |                     | 13.5%               |      -32.5 | selected    |                                                                          | +0.003 (+0.4) |
|      54 |              |             |                |                    |             |                     | 1.7%                |      -28.9 | selected    |                                                                          | +0.038 (+7.0) |
|      55 |              |             |                |                    |             |                     | 0.6%                |      -20.4 | ADF budget  | ADF stat=-20.4 outside top 33                                            | +0.024 (+4.2) |
|      56 |              |             |                |                    |             |                     |                     |            | unavailable | needs historical market capitalisation (only today's value is available) |               |
|      57 | x            |             |                |                    |             |                     | 0.8%                |      -33.2 | redundant   | \|rho\|=0.97 with alpha041                                               | +0.017 (+2.8) |
|      58 | x            |             |                | x                  |             | x                   | 0.4%                |      -32.4 | selected    |                                                                          | +0.000 (+0.0) |
|      59 | x            |             |                | x                  |             | x                   | 0.7%                |      -22.8 | ADF budget  | ADF stat=-22.8 outside top 33                                            | +0.004 (+0.8) |
|      60 |              |             |                |                    |             |                     | 2.0%                |      -28.4 | selected    |                                                                          | -0.009 (-1.3) |
|      61 | x            | x           |                |                    | x           | x                   | 5.8%                |      -16.1 | ADF budget  | ADF stat=-16.1 outside top 33                                            | +0.012 (+1.6) |
|      62 | x            | x           |                |                    | x           | x                   | 1.2%                |      -22   | ADF budget  | ADF stat=-22.0 outside top 33                                            | -0.008 (-1.4) |
|      63 | x            | x           |                | x                  |             | x                   | 7.0%                |      -13.2 | ADF budget  | ADF stat=-13.2 outside top 33                                            | +0.027 (+4.6) |
|      64 | x            | x           |                |                    | x           | x                   | 4.2%                |      -18.8 | ADF budget  | ADF stat=-18.8 outside top 33                                            | +0.012 (+1.8) |
|      65 | x            | x           |                |                    | x           | x                   | 1.9%                |      -20.7 | ADF budget  | ADF stat=-20.7 outside top 33                                            | +0.027 (+4.0) |
|      66 | x            |             |                |                    |             | x                   | 23.8%               |      -17.3 | ADF budget  | ADF stat=-17.3 outside top 33                                            | -0.000 (-0.1) |
|      67 | x            | x           |                | x                  |             | x                   | 0.7%                |      -26.1 | ADF budget  | ADF stat=-26.1 outside top 33                                            | -0.020 (-3.8) |
|      68 |              | x           |                |                    | x           | x                   | 0.9%                |      -27.1 | selected    |                                                                          | +0.003 (+0.5) |
|      69 | x            | x           |                | x                  |             | x                   | 0.8%                |      -26.7 | selected    |                                                                          | +0.030 (+5.2) |
|      70 | x            | x           |                | x                  |             | x                   | 2.1%                |      -22.9 | ADF budget  | ADF stat=-22.9 outside top 33                                            | -0.007 (-1.2) |
|      71 | x            | x           |                |                    |             | x                   | 6.6%                |      -23.5 | ADF budget  | ADF stat=-23.5 outside top 33                                            | -0.004 (-0.7) |
|      72 | x            | x           |                |                    |             | x                   | 1.4%                |      -24.4 | ADF budget  | ADF stat=-24.4 outside top 33                                            | +0.007 (+1.1) |
|      73 | x            |             |                |                    |             | x                   | 0.6%                |      -29.1 | selected    |                                                                          | +0.022 (+3.2) |
|      74 | x            | x           |                |                    | x           | x                   | 2.1%                |      -17.1 | ADF budget  | ADF stat=-17.1 outside top 33                                            | +0.014 (+2.3) |
|      75 | x            | x           |                |                    | x           | x                   | 1.5%                |      -24.1 | ADF budget  | ADF stat=-24.1 outside top 33                                            | +0.006 (+1.1) |
|      76 | x            | x           |                | x                  |             | x                   | 4.0%                |      -15.4 | ADF budget  | ADF stat=-15.4 outside top 33                                            | +0.005 (+0.9) |
|      77 | x            | x           |                |                    |             | x                   | 1.2%                |      -19.4 | ADF budget  | ADF stat=-19.4 outside top 33                                            | +0.019 (+2.6) |
|      78 | x            | x           |                |                    |             | x                   | 1.6%                |      -17.6 | ADF budget  | ADF stat=-17.6 outside top 33                                            | +0.010 (+1.6) |
|      79 | x            | x           |                | x                  | x           | x                   | 5.0%                |      -24.9 | ADF budget  | ADF stat=-24.9 outside top 33                                            | -0.001 (-0.3) |
|      80 |              | x           |                | x                  |             | x                   | 0.5%                |      -28.7 | selected    |                                                                          | +0.017 (+3.1) |
|      81 | x            | x           |                |                    | x           | x                   | 2.1%                |      -20.4 | ADF budget  | ADF stat=-20.4 outside top 33                                            | +0.010 (+1.9) |
|      82 |              |             |                | x                  |             | x                   | 0.9%                |      -16.3 | ADF budget  | ADF stat=-16.3 outside top 33                                            | +0.007 (+1.3) |
|      83 | x            |             |                |                    |             |                     | 1.9%                |      -32.5 | redundant   | \|rho\|=0.95 with alpha041                                               | +0.008 (+1.3) |
|      84 | x            |             |                |                    |             | x                   | 0.9%                |      -27.2 | selected    |                                                                          | +0.013 (+1.8) |
|      85 |              | x           |                |                    |             | x                   | 1.0%                |      -19.5 | ADF budget  | ADF stat=-19.5 outside top 33                                            | +0.003 (+0.5) |
|      86 | x            | x           |                |                    | x           | x                   | 1.4%                |      -28.1 | selected    |                                                                          | +0.009 (+1.5) |
|      87 | x            | x           |                | x                  |             | x                   | 3.1%                |      -23.9 | ADF budget  | ADF stat=-23.9 outside top 33                                            | +0.005 (+0.8) |
|      88 |              | x           |                |                    |             | x                   | 2.5%                |      -15.5 | ADF budget  | ADF stat=-15.5 outside top 33                                            | +0.038 (+5.4) |
|      89 | x            | x           |                | x                  |             | x                   | 0.7%                |      -24.7 | ADF budget  | ADF stat=-24.7 outside top 33                                            | +0.011 (+2.1) |
|      90 |              | x           |                | x                  |             | x                   | 1.2%                |      -27.7 | selected    |                                                                          | -0.003 (-0.5) |
|      91 | x            | x           |                | x                  |             | x                   | 0.9%                |      -27.2 | selected    |                                                                          | +0.004 (+0.8) |
|      92 |              | x           |                |                    | x           | x                   | 1.2%                |      -22.1 | ADF budget  | ADF stat=-22.1 outside top 33                                            | +0.011 (+2.0) |
|      93 | x            | x           |                | x                  |             | x                   | 3.4%                |      -15.7 | ADF budget  | ADF stat=-15.7 outside top 33                                            | +0.000 (+0.0) |
|      94 | x            | x           |                |                    |             | x                   | 2.1%                |      -19.5 | ADF budget  | ADF stat=-19.5 outside top 33                                            | +0.016 (+2.3) |
|      95 |              | x           |                |                    | x           | x                   | 2.1%                |      -18.8 | ADF budget  | ADF stat=-18.8 outside top 33                                            | +0.016 (+2.7) |
|      96 | x            | x           |                |                    |             | x                   | 2.8%                |      -23.4 | ADF budget  | ADF stat=-23.4 outside top 33                                            | +0.002 (+0.4) |
|      97 | x            | x           |                | x                  |             | x                   | 3.2%                |      -18.6 | ADF budget  | ADF stat=-18.6 outside top 33                                            | +0.018 (+3.4) |
|      98 | x            | x           |                |                    |             | x                   | 1.3%                |      -24.1 | ADF budget  | ADF stat=-24.1 outside top 33                                            | +0.006 (+1.0) |
|      99 |              | x           |                |                    | x           | x                   | 2.3%                |      -19.7 | ADF budget  | ADF stat=-19.7 outside top 33                                            | +0.018 (+3.2) |
|     100 |              | x           | x              | x                  |             |                     | 2.4%                |      -29.8 | selected    |                                                                          | -0.014 (-2.6) |
|     101 |              |             |                |                    |             |                     | 0.0%                |      -35.3 | redundant   | \|rho\|=0.87 with alpha033                                               | +0.014 (+2.0) |

Flags: *vwap proxy* = uses the (H+L+C)/3 stand-in; *adv* = uses average traded value (EGP)
or shares; *industry neutral* = demeaned within TradingView groups; *condition* = uses a
condition or comparison; *fractional window* = has non-integer windows (floored).
