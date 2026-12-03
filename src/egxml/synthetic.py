"""Synthetic OHLCV panels with known properties, for testing the pipeline (AFML ch. 13 idea).

- random_walk_panel: no predictability at all. A correct, leakage-free pipeline must
  find nothing here (AUC ~ 0.5). If it "finds" something, the pipeline leaks.
- trending_panel: returns have persistent trends (AR on recent mean return), so
  momentum features genuinely predict triple-barrier labels. The pipeline should
  find this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _to_ohlcv(close: np.ndarray, idx: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    prev = np.concatenate([[close[0]], close[:-1]])
    open_ = prev * np.exp(rng.normal(0, 0.002, len(close)))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.005, len(close))))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.005, len(close))))
    volume = rng.lognormal(12, 0.5, len(close)).round()
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)


def random_walk_panel(n_tickers: int = 20, n_days: int = 2500, vol: float = 0.02,
                      market_beta: float = 0.5, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Unpredictable returns with a common market factor (stocks co-move, like EGX)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n_days)
    market = rng.normal(0, vol, n_days)
    out = {}
    for i in range(n_tickers):
        r = market_beta * market + np.sqrt(1 - market_beta ** 2) * rng.normal(0, vol, n_days)
        out[f"S{i:02d}"] = _to_ohlcv(100 * np.exp(np.cumsum(r)), idx, rng)
    return out


def trending_panel(n_tickers: int = 20, n_days: int = 2500, vol: float = 0.02,
                   persistence: float = 0.6, window: int = 10, seed: int = 0) -> dict[str, pd.DataFrame]:
    """r_t = persistence x mean(r_{t-window..t-1}) + noise: past returns predict future ones."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n_days)
    out = {}
    for i in range(n_tickers):
        eps = rng.normal(0, vol, n_days)
        r = np.zeros(n_days)
        for t in range(n_days):
            past = r[max(0, t - window):t]
            r[t] = (persistence * past.mean() if past.size else 0.0) + eps[t]
        out[f"T{i:02d}"] = _to_ohlcv(100 * np.exp(np.cumsum(r)), idx, rng)
    return out
