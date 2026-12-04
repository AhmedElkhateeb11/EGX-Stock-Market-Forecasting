"""Put every stock on the market's trading calendar.

TradingView leaves out the days on which a stock did not trade. Most EGX stocks miss
a few such days a year (median 36 of ~4,100 days since 2010). Rolling-window features
with strict NaN handling then lose a whole window after every missing day: a 250-day
correlation would be NaN almost always.

align_to_calendar reindexes each stock to the market calendar (the EGX30 index days)
between its own first and last bar, and fills a missing day as a NO-TRADE bar:
open = high = low = close = previous close, volume = 0. The fill is forward-only and
limited to max_fill consecutive days (pandas ffill(limit=...)), so it never uses
information from after the day being filled: the first max_fill days of a long
suspension are filled, the rest stay NaN. A column 'filled' marks filled rows.
"""
from __future__ import annotations

import pandas as pd

PRICE_COLS = ("open", "high", "low", "close")


def align_series(df: pd.DataFrame, calendar: pd.DatetimeIndex, max_fill: int = 5) -> pd.DataFrame:
    if df.empty:
        return df.assign(filled=pd.Series(dtype=bool))
    cal = calendar[(calendar >= df.index.min()) & (calendar <= df.index.max())]
    out = df.reindex(cal)
    missing = out["close"].isna()
    prev_close = out["close"].ffill(limit=max_fill)
    fill = missing & prev_close.notna()
    for c in PRICE_COLS:
        out.loc[fill, c] = prev_close[fill]
    out.loc[fill, "volume"] = 0.0
    out["filled"] = fill
    return out


def align_to_calendar(prices: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex,
                      max_fill: int = 5) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Aligned prices and a per-ticker summary (calendar days, filled, still missing, dropped off-calendar)."""
    calendar = pd.DatetimeIndex(calendar).sort_values().unique()
    out, rows = {}, []
    for t, df in prices.items():
        a = align_series(df, calendar, max_fill)
        out[t] = a
        rows.append({"ticker": t, "days": len(a), "filled": int(a["filled"].sum()) if len(a) else 0,
                     "still_missing": int(a["close"].isna().sum()) if len(a) else 0,
                     "off_calendar_dropped": int(len(df.index.difference(calendar)))})
    return out, pd.DataFrame(rows)
