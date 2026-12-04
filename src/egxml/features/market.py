"""Market and currency regime features, one row per trading day (same value for every stock).

All values at date d use data up to the close of d only. The USD/EGP series trades on
a different week (Mon-Fri vs EGX Sun-Thu), so it is aligned with the last value dated
strictly BEFORE d: a conservative lag that avoids any doubt about closing times.

Columns
  mkt_ret_20d, mkt_ret_60d   EGX30 log return over 20 / 60 days
  mkt_vol_20d                EGX30 annualised volatility (20 days)
  mkt_vol_ratio              20-day over 120-day volatility (volatility regime)
  mkt_px_to_sma200           EGX30 close / SMA200 - 1 (trend regime)
  mkt_drawdown_250           EGX30 close / 250-day high - 1
  mkt_bsadf                  backward sup-ADF of EGX30 (explosiveness, either direction)
  breadth_sma200             share of universe stocks above their own SMA200
  breadth_up_20d             share of universe stocks with a positive 20-day return
  fx_chg_20d, fx_chg_120d    USD/EGP log change over 20 / 120 days (devaluation regime)
  fx_vol_60d                 USD/EGP annualised volatility (60 days)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .structural_breaks import bsadf


def asof_before(s: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """For each date d in calendar, the last value of s dated strictly before d."""
    u = s.index.union(calendar)
    return s.reindex(u).ffill().shift(1).reindex(calendar)


def _breadth(stock_closes: pd.DataFrame, min_names: int = 20) -> pd.DataFrame:
    sma = stock_closes.rolling(200, min_periods=200).mean()
    valid = sma.notna() & stock_closes.notna()
    above = (stock_closes > sma) & valid
    n = valid.sum(axis=1)
    r20 = np.log(stock_closes).diff(20)
    up = (r20 > 0) & r20.notna()
    n20 = r20.notna().sum(axis=1)
    return pd.DataFrame({
        "breadth_sma200": (above.sum(axis=1) / n).where(n >= min_names),
        "breadth_up_20d": (up.sum(axis=1) / n20).where(n20 >= min_names),
    })


def market_features(index_close: pd.Series, stock_closes: pd.DataFrame,
                    fx_close: pd.Series | None = None, bsadf_step: int = 5) -> pd.DataFrame:
    """Daily regime features on the index's calendar."""
    idx = index_close.dropna()
    cal = idx.index
    lr = np.log(idx).diff()
    out = pd.DataFrame(index=cal)
    out["mkt_ret_20d"] = np.log(idx).diff(20)
    out["mkt_ret_60d"] = np.log(idx).diff(60)
    vol20 = lr.rolling(20, min_periods=20).std() * np.sqrt(252)
    vol120 = lr.rolling(120, min_periods=120).std() * np.sqrt(252)
    out["mkt_vol_20d"] = vol20
    out["mkt_vol_ratio"] = vol20 / vol120
    out["mkt_px_to_sma200"] = idx / idx.rolling(200, min_periods=200).mean() - 1
    out["mkt_drawdown_250"] = idx / idx.rolling(250, min_periods=250).max() - 1
    out["mkt_bsadf"] = bsadf(np.log(idx), step=bsadf_step).reindex(cal)
    out = out.join(_breadth(stock_closes.reindex(cal)))
    if fx_close is not None:
        fx = fx_close.dropna()
        fx_level = asof_before(np.log(fx), cal)
        out["fx_chg_20d"] = fx_level - fx_level.shift(20)
        out["fx_chg_120d"] = fx_level - fx_level.shift(120)
        fx_vol = np.log(fx).diff().rolling(60, min_periods=40).std() * np.sqrt(252)
        out["fx_vol_60d"] = asof_before(fx_vol, cal)
    return out.replace([np.inf, -np.inf], np.nan)
