# egx-ml-forecasting

Leakage-aware machine-learning forecasting and backtesting for **Egyptian Exchange (EGX)** equities.
Graduation project, 2026–27. Research and decision support only: **not investment advice**.

It builds on our earlier single-stock prototype [afml-multi-stock-pipeline](https://github.com/AhmedElkhateeb11/afml-multi-stock-pipeline)
(NVDA, methods from López de Prado, *Advances in Financial Machine Learning*, 2018). Modules ported from it are
marked in their docstrings, together with the fixes made.

## Status (v0.1, Dec 2026)

| Part | State |
|---|---|
| Data: cache loader, price repair (unadjusted splits, bad ticks), market-calendar alignment, liquidity/quality screen | done |
| Labels: per-ticker CUSUM events, triple barrier (trading-day horizon), sample weights | done |
| Features: technical, volatility, liquidity, microstructure, entropy, fracdiff, BSADF bubble statistic | done |
| Features: 100 of Kakushadze's *101 Formulaic Alphas* (alpha 56 needs historical market cap) + selection funnel, see [docs/alphas.md](docs/alphas.md) | done |
| Validation: time-based purged k-fold for panels, walk-forward, combinatorial purged CV, locked holdout | done |
| Backtest: rule baselines (buy & hold, SMA200, breakout, RSI-2), metrics incl. DSR, bet sizing | done |
| Phase B: point-in-time universe, regime features, nested-tuned calibrated models, meta-labeling (rule and nested ML primary), bet sizing + portfolio backtest, MDI / MDA / clustered MDA / SFI, 37-check automated audit, see [docs/phase_b.md](docs/phase_b.md) | done |
| Phase C: walk-forward model comparison, cash yield, abstention v1, one reading of the 2024+ holdout | next |
| Deep sequence models, dashboard | later |

## Layout

```
configs/egx_daily.yaml     every research setting (universe, barriers, costs, splits, holdout)
src/egxml/
  data/        loaders.py (price cache) · repair.py (jumps) · calendar.py (no-trade days) · universe.py (screen, point-in-time eligibility)
  labeling/    events.py (CUSUM) · barriers.py (triple barrier) · weights.py (uniqueness, attribution, decay, seq. bootstrap)
  features/    technical.py · fracdiff.py · structural_breaks.py (BSADF) · market.py (regime) · build.py (event matrix)
  alphas/      operators.py · inputs.py · formulas.py (alphas 1-101) · engine.py · funnel.py
  validation/  splitters.py (PanelPurgedKFold, WalkForward, PanelCombinatorialPurgedCV, split_holdout, leakage_report)
  models/      zoo.py · cv.py (nested tuning + calibration) · meta.py (meta-labeling) · importance.py · evaluate.py
  audit/       checks.py (37 automated checks; a failed check makes a run "not final")
  pipeline/    dev_data.py (development data, holdout never loaded) · phase_b.py
  backtest/    rules.py (baselines) · metrics.py (Sharpe, PSR, DSR, drawdown, PF) · sizing.py · portfolio.py
  synthetic.py random-walk and trending panels for testing
scripts/       run_alphas_egx.py · alpha_table.py · run_phase_b.py (--dry-run: synthetic) · phase_b_report.py
notebooks/     01_sma200_study.ipynb (also downloads and caches the EGX data)
docs/          alphas.md · phase_b.md
tests/         unit tests + end-to-end leakage canaries
```

## Getting the data

Price data is **not** stored in this repository (TradingView terms and size).
Run `notebooks/01_sma200_study.ipynb` in Google Colab: it downloads daily history for EGX stocks, indices and USD/EGP
through TradingView, caches it on Google Drive, and exports `egx_cache_<date>.zip`. Unzip it to `data/egx_cache/`.

## Install and test

```bash
pip install -e ".[dev]"        # add ".[boost]" for LightGBM / XGBoost / SHAP
pytest
```

The test suite includes two **leakage canaries**: the full pipeline (events → labels → weights → features →
purged CV → logistic regression) must score AUC ≈ 0.5 on a pure random-walk panel and clearly above 0.5 on a
panel with a planted trend. Current values: 0.490 and 0.751.

## Conventions

- Signals use data up to the **close** of day *s*; trades execute at the **open** of day *s+1*.
- **Long-only**: short selling on EGX was not available for most of the sample.
- Costs are charged on every position change (base 15 bps per side, stress 30 bps).
- Every train/test decision is made on **dates**, across all tickers, never on row positions.

## License

MIT, see [LICENSE](LICENSE).
