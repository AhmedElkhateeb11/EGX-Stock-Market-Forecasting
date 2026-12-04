"""Inputs of the 101 alphas on a daily EGX panel.

Paper input           Here
-------------------   -----------------------------------------------------------------
open/high/low/close   repaired daily prices (egxml.data.repair)
volume                daily shares traded
returns               close-to-close return (NaN after a missing day: no return across gaps)
vwap                  (high + low + close) / 3: daily stand-in, no intraday data on EGX
adv{d}                average daily VALUE traded (close x volume) over the past d days;
                      where a formula sets adv{d} against volume itself (volume / adv20,
                      adv20 < volume) the share count average is used, so the units match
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
    _adv: dict[tuple, pd.DataFrame] = field(default_factory=dict, repr=False)

    def adv(self, d) -> pd.DataFrame:
        """Average daily value traded (close x volume, EGP) over the past d days: the paper's adv{d}."""
        d = max(1, int(np.floor(d)))
        if ("value", d) not in self._adv:
            value = self.close * self.volume
            self._adv[("value", d)] = value.rolling(d, min_periods=d).mean()
        return self._adv[("value", d)]

    def adv_shares(self, d) -> pd.DataFrame:
        """Average daily SHARES traded over d days. Used where a formula compares adv{d} with
        volume directly (alphas 7, 17, 21, 39, 43, 47, 100): the ratio is meant as relative
        volume, and mixing EGP with shares would turn it into 1/price."""
        d = max(1, int(np.floor(d)))
        if ("shares", d) not in self._adv:
            self._adv[("shares", d)] = self.volume.rolling(d, min_periods=d).mean()
        return self._adv[("shares", d)]

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)


def build_groups(tickers: list[str], snapshot: pd.DataFrame | None, min_group_size: int = 3) -> dict[str, pd.Series]:
    """Sector / industry labels per ticker with small groups merged upward.

    industry with fewer than min_group_size stocks -> its sector;
    sector with fewer than min_group_size stocks -> 'Other'.

    Group sizes are counted over the WHOLE snapshot list, not over the tickers passed
    in. Counting over the panel's tickers made the merges depend on which stocks have
    data, so cutting the data at an earlier date (fewer listed stocks) changed the
    groups and with them every industry-neutralised alpha at earlier dates: a
    look-ahead found by the Phase B audit (check F4).
    """
    if snapshot is None:
        one = pd.Series("All", index=tickers)
        return {"sector": one, "industry": one, "subindustry": one}
    s = snapshot.drop_duplicates("name").set_index("name")
    sector = s["sector"].fillna("Other")
    small_sector = sector.map(sector.value_counts()) < min_group_size
    sector = sector.where(~small_sector, "Other")
    industry = s["industry"].fillna(sector)
    small_ind = industry.map(industry.value_counts()) < min_group_size
    industry = industry.where(~small_ind, "sector:" + sector)
    sector = sector.reindex(tickers).fillna("Other")
    industry = industry.reindex(tickers).fillna("Other")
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
