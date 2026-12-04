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
