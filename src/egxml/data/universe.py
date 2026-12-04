"""Data-quality flags and the liquidity screen that defines the tradable universe.

Ported from the SMA200 study notebook. EGX specifics:
- daily price limit is +/-20% for most active stocks, so a one-day move beyond
  ~35% almost always means an unadjusted split / bonus share / demerger;
- many stocks trade thinly: zero-volume days and stale prices are common.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def quality_row(name: str, df: pd.DataFrame, liq_lookback: int = 504,
                max_abs_ret: float = 0.35) -> dict:
    r = df["close"].pct_change()
    tail = df.iloc[-liq_lookback:]
    has_vol = "volume" in df and df["volume"].fillna(0).sum() > 0
    return {
        "ticker": name, "start": df.index[0], "end": df.index[-1], "bars": len(df),
        "median_value_egp": float((tail["close"] * tail["volume"]).median()) if has_vol else np.nan,
        "zero_volume_share": float((tail["volume"] == 0).mean()) if has_vol else np.nan,
        "big_jumps": int((r.abs() > max_abs_ret).sum()),
        "max_abs_ret": float(r.abs().max()),
        "limit_days": int((r.abs() >= 0.195).sum()),
    }


def screen_universe(prices: dict[str, pd.DataFrame], min_history_days: int = 756,
                    liq_lookback_days: int = 504, min_median_value_egp: float = 2e6,
                    max_zero_volume_share: float = 0.10, max_abs_daily_ret: float = 0.35,
                    is_stock: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Quality report for every series and the list of tickers that pass all checks."""
    rep = pd.DataFrame([quality_row(k, v, liq_lookback_days, max_abs_daily_ret) for k, v in prices.items()])
    if rep.empty:
        return rep, []
    reasons = pd.Series("", index=rep.index)
    reasons[rep["bars"] < min_history_days] += "short history; "
    if is_stock:
        reasons[rep["median_value_egp"].fillna(0) < min_median_value_egp] += "illiquid; "
        reasons[rep["zero_volume_share"].fillna(1) > max_zero_volume_share] += "many zero-volume days; "
    reasons[rep["big_jumps"] > 0] += "suspicious jump; "
    rep["dropped_because"] = reasons.str.rstrip("; ")
    keep = rep.loc[rep["dropped_because"] == "", "ticker"].tolist()
    return rep, keep


def point_in_time_eligibility(prices: dict[str, pd.DataFrame], fx_before: pd.Series,
                              min_value_usd: float = 40_000, lookback: int = 250,
                              max_zero_volume_share: float = 0.10, min_history: int = 750,
                              min_periods: int = 200) -> pd.DataFrame:
    """Which stocks are tradable on each date, judged only on data up to that date.

    A stock is eligible on day d if, over the `lookback` days to d, its median daily
    value traded is at least `min_value_usd` (EGP converted with the USD/EGP rate known
    before d, so the hurdle does not shrink with inflation and devaluations), at most
    `max_zero_volume_share` of its days had no volume, and it has `min_history` bars.

    prices: frames aligned to one calendar (data/calendar.py); fx_before: USD/EGP on that
    calendar, value known before each day (features/market.asof_before).
    Returns a bool DataFrame (date x ticker).
    """
    cal = fx_before.index
    close = pd.DataFrame({t: d["close"] for t, d in prices.items()}).reindex(cal)
    vol = pd.DataFrame({t: d["volume"] for t, d in prices.items()}).reindex(cal)
    has = close.notna()
    value = (close * vol).where(has)
    med_usd = value.rolling(lookback, min_periods=min_periods).median().div(fx_before.ffill(), axis=0)
    zero = (vol == 0).astype(float).where(has).rolling(lookback, min_periods=min_periods).mean()
    bars = has.astype(int).cumsum()
    return (med_usd >= min_value_usd) & (zero <= max_zero_volume_share) & (bars >= min_history) & has
