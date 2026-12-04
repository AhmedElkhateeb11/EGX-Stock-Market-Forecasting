"""Event sampling: when is something worth labelling? (AFML ch. 2.5)

Ported from afml-multi-stock-pipeline/src/data_structures.py with two fixes:
- the CUSUM update follows AFML Snippet 2.4 (the old version subtracted h inside
  the update *and* compared with h, i.e. an effective threshold of about 2h);
- the threshold can be a time-varying series (k x daily volatility), so one
  setting works for calm and volatile stocks alike.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def get_daily_vol(close: pd.Series, span: int = 50) -> pd.Series:
    """EWMA standard deviation of daily log returns. Uses data up to and including each day."""
    log_ret = np.log(close).diff()
    return log_ret.ewm(span=span, min_periods=span).std()


def cusum_events(close: pd.Series, threshold: float | pd.Series) -> pd.Series:
    """Symmetric CUSUM filter on log returns (AFML Snippet 2.4), with the direction of each event.

    S+_t = max(0, S+_{t-1} + r_t),  S-_t = min(0, S-_{t-1} + r_t)
    An event fires at t when S+_t > h_t (side +1, an upward run) or S-_t < -h_t
    (side -1, a downward run); both sums then reset.

    threshold: a constant h, or a Series h_t aligned to close (NaN = no event possible).
    Returns a Series of sides (+1 / -1) indexed by event date.
    """
    r = np.log(close).diff()
    if isinstance(threshold, pd.Series):
        h = threshold.reindex(r.index).to_numpy(dtype=float)
    else:
        h = np.full(len(r), float(threshold))
    rv = r.to_numpy(dtype=float)

    dates, sides = [], []
    s_pos = s_neg = 0.0
    for i in range(1, len(rv)):
        if np.isnan(rv[i]) or np.isnan(h[i]):
            continue
        s_pos = max(0.0, s_pos + rv[i])
        s_neg = min(0.0, s_neg + rv[i])
        if s_pos > h[i]:
            dates.append(r.index[i]); sides.append(1)
            s_pos = s_neg = 0.0
        elif s_neg < -h[i]:
            dates.append(r.index[i]); sides.append(-1)
            s_pos = s_neg = 0.0
    return pd.Series(sides, index=pd.DatetimeIndex(dates), name="cusum_side", dtype=int)


def cusum_filter(close: pd.Series, threshold: float | pd.Series) -> pd.DatetimeIndex:
    """Event dates of the symmetric CUSUM filter (see cusum_events)."""
    return cusum_events(close, threshold).index


def panel_cusum_sides(prices: dict[str, pd.DataFrame], k: float = 2.0,
                      vol_span: int = 50) -> dict[str, pd.Series]:
    """CUSUM events with their direction for every ticker (threshold k x daily vol)."""
    return {t: cusum_events(df["close"], k * get_daily_vol(df["close"], vol_span)) for t, df in prices.items()}


def attach_cusum_side(events: pd.DataFrame, sides: dict[str, pd.Series]) -> pd.DataFrame:
    """Add a cusum_side column (+1 / -1) to an events table with ticker and t0 columns."""
    out = events.copy()
    out["cusum_side"] = [int(sides[t].get(d, 0)) for t, d in zip(out["ticker"], pd.DatetimeIndex(out["t0"]))]
    return out


def panel_cusum_events(prices: dict[str, pd.DataFrame], k: float = 2.0,
                       vol_span: int = 50) -> dict[str, pd.DatetimeIndex]:
    """CUSUM events per ticker with threshold h_t = k x daily vol of that ticker."""
    out = {}
    for ticker, df in prices.items():
        close = df["close"]
        out[ticker] = cusum_filter(close, k * get_daily_vol(close, vol_span))
    return out
