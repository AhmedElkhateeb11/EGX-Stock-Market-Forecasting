"""Inputs of the 101 alphas on a daily EGX panel.

Paper input           Here
-------------------   -----------------------------------------------------------------
open/high/low/close   repaired daily prices (egxml.data.repair)
volume                daily shares traded
returns               close-to-close return (NaN after a missing day: no return across gaps)
vwap                  (high + low + close) / 3: daily stand-in, no intraday data on EGX
adv{d}                average daily VALUE traded (close x volume) over the past d days
cap                   NOT AVAILABLE: only today's market cap is known -> alphas using it are skipped
IndClass.sector       TradingView sector
IndClass.industry     TradingView industry, falling back to sector when < min_group_size stocks
IndClass.subindustry  same as industry (TradingView has no finer level)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OHLCV = ("open", "high", "low", "close", "volume")


@dataclass
class AlphaInputs:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    returns: pd.DataFrame
    vwap: pd.DataFrame
    groups: dict[str, pd.Series] = field(default_factory=dict)   # 'sector' / 'industry' / 'subindustry'
    _adv: dict[int, pd.DataFrame] = field(default_factory=dict, repr=False)

    def adv(self, d) -> pd.DataFrame:
        d = max(1, int(np.floor(d)))
        if d not in self._adv:
            value = self.close * self.volume
            self._adv[d] = value.rolling(d, min_periods=d).mean()
        return self._adv[d]

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)


def build_groups(tickers: list[str], snapshot: pd.DataFrame | None, min_group_size: int = 3) -> dict[str, pd.Series]:
    """Sector / industry labels per ticker with small groups merged upward.

    industry with fewer than min_group_size stocks in the universe -> its sector;
    sector with fewer than min_group_size stocks -> 'Other'.
    """
    if snapshot is None:
        one = pd.Series("All", index=tickers)
        return {"sector": one, "industry": one, "subindustry": one}
    s = snapshot.drop_duplicates("name").set_index("name").reindex(tickers)
    sector = s["sector"].fillna("Other")
    small_sector = sector.map(sector.value_counts()) < min_group_size
    sector = sector.where(~small_sector, "Other")
    industry = s["industry"].fillna(sector)
    small_ind = industry.map(industry.value_counts()) < min_group_size
    industry = industry.where(~small_ind, "sector:" + sector)
    return {"sector": sector, "industry": industry, "subindustry": industry}


def build_inputs(prices: dict[str, pd.DataFrame], snapshot: pd.DataFrame | None = None,
                 min_group_size: int = 3, start: str | None = None) -> AlphaInputs:
    """Wide (date x ticker) inputs on the union of all tickers' trading days."""
    tickers = sorted(prices)
    wide = {c: pd.DataFrame({t: prices[t][c] for t in tickers}).sort_index() for c in OHLCV}
    if start is not None:
        wide = {c: v.loc[start:] for c, v in wide.items()}
    close = wide["close"]
    return AlphaInputs(
        open=wide["open"], high=wide["high"], low=wide["low"], close=close, volume=wide["volume"],
        returns=close.pct_change(fill_method=None),
        vwap=(wide["high"] + wide["low"] + close) / 3.0,
        groups=build_groups(tickers, snapshot, min_group_size),
    )
