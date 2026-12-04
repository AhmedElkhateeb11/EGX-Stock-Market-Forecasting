"""From event-level bets to a daily long-only portfolio (AFML ch. 10).

1. size each proposed trade:  'all' -> 1;  'filter' -> 1 if P(profit) > threshold;
   'size' -> 2*Phi(z) - 1 from the calibrated probability (Snippet 10.1), clipped at 0
   (long-only), rounded to `step`;
2. per stock and day, average the sizes of the bets that are open at that close
   (t0 <= d < t1), counting only bets with a size above 0 (Snippet 10.2: a rejected
   proposal must not dilute the accepted ones);
3. portfolio weights: each stock gets its average size / max_positions, scaled down
   when more than max_positions units are wanted, so gross exposure never exceeds 1;
4. execution: weights decided at the close of day d are traded at the open of d+1 and
   held to the next open; cost_per_side is charged on every change of weight. A stock
   that does not trade on a day (no volume, or no price) cannot be bought or sold
   then: its position stays as it was until its next trading day (about 1% of entries
   and exits on EGX would otherwise fill at a stale price).

Simplifications, stated: cash earns nothing (EGP deposit rates were high, which
understates strategies that are often in cash); daily re-targeting ignores the drift
of weights between trades; an exit is assumed possible at the next open even after a
limit-down day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import summary
from .rules import execution_price
from .sizing import size_from_prob


def bet_sizes(prob, mode: str = "size", threshold: float = 0.5, step: float = 0.1) -> np.ndarray:
    p = pd.Series(np.asarray(prob, dtype=float))
    if mode == "all":
        return np.ones(len(p))
    if mode == "filter":
        return (p > threshold).astype(float).to_numpy()
    if mode == "size":
        return size_from_prob(p.fillna(0.5), side=1.0, step=step).clip(lower=0.0, upper=1.0).to_numpy()
    raise ValueError(f"unknown sizing mode {mode!r}")


def active_average(bets: pd.DataFrame, calendar: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """date x ticker: mean size of the bets open at each close (t0 <= d < t1); 0 if none."""
    cal = pd.DatetimeIndex(calendar)
    out = pd.DataFrame(0.0, index=cal, columns=tickers)
    live = bets[bets["size"] > 0]
    for t, g in live.groupby("ticker", sort=False):
        a = cal.searchsorted(pd.DatetimeIndex(g["t0"]), side="left")
        b = cal.searchsorted(pd.DatetimeIndex(g["t1"]), side="left")
        s, c = np.zeros(len(cal) + 1), np.zeros(len(cal) + 1)
        np.add.at(s, a, g["size"].to_numpy())
        np.add.at(s, b, -g["size"].to_numpy())
        np.add.at(c, a, 1)
        np.add.at(c, b, -1)
        ss, cc = np.cumsum(s[:-1]), np.cumsum(c[:-1])
        out[t] = np.where(cc > 0.5, ss / np.maximum(cc, 1), 0.0)
    return out


def target_weights(avg: pd.DataFrame, max_positions: int = 20) -> pd.DataFrame:
    gross = avg.sum(axis=1)
    return avg.div(np.maximum(gross, max_positions), axis=0)


def execution_returns(prices: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """R[d] = P[d+1] / P[d] - 1 with P the execution (open) price; 0 where a price is missing."""
    px = pd.DataFrame({t: execution_price(df) for t, df in prices.items()}).reindex(calendar)
    return (px.shift(-1) / px - 1).fillna(0.0)


def tradable_mask(prices: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """True where the stock actually traded that day (a price and volume > 0)."""
    return pd.DataFrame({t: (d["close"].notna() & (d["volume"] > 0)) for t, d in prices.items()}
                        ).reindex(calendar).fillna(False).astype(bool)


def actual_positions(weights: pd.DataFrame, R: pd.DataFrame, tradable: pd.DataFrame | None = None) -> pd.DataFrame:
    """Position held over day d: the target decided at d-1, applied only if the stock trades on d."""
    W = weights.reindex(index=R.index, columns=R.columns).fillna(0.0)
    pos = W.shift(1).fillna(0.0)
    if tradable is not None:
        t = tradable.reindex(index=R.index, columns=R.columns).fillna(False).astype(bool)
        pos = pos.where(t).ffill().fillna(0.0)
    return pos


def run_portfolio(weights: pd.DataFrame, R: pd.DataFrame, cost_per_side: float,
                  start: pd.Timestamp | None = None, tradable: pd.DataFrame | None = None) -> pd.DataFrame:
    """Daily gross / cost / net return, exposure and turnover (see actual_positions)."""
    pos = actual_positions(weights, R, tradable)
    trade = pos.diff().abs()
    trade.iloc[0] = pos.iloc[0].abs()
    d = pd.DataFrame({"gross": (pos * R).sum(axis=1), "cost": trade.sum(axis=1) * cost_per_side,
                      "exposure": pos.sum(axis=1), "turnover": trade.sum(axis=1)}, index=R.index)
    d["net"] = d["gross"] - d["cost"]
    d = d.iloc[:-1]                                    # the last day has no next open
    keep = d.index if start is None else d.index[d.index >= start]
    d = d.loc[keep]
    d.attrs["positions"] = pos.loc[keep]
    return d


def equal_weight(mask: pd.DataFrame) -> pd.DataFrame:
    m = mask.astype(float)
    n = m.sum(axis=1)
    return m.div(n.where(n > 0), axis=0).fillna(0.0)


def strategy_table(results: dict[str, pd.DataFrame], n_trials: dict[str, int] | None = None) -> pd.DataFrame:
    rows = {}
    for name, d in results.items():
        s = summary(d["net"], n_trials=(n_trials or {}).get(name, 1))
        s["exposure"] = float(d["exposure"].mean())
        s["turnover_yr"] = float(d["turnover"].mean() * 252 / 2)
        s["cost_yr"] = float(d["cost"].mean() * 252)
        rows[name] = s
    return pd.DataFrame(rows).T


def limit_day_entries(bets: pd.DataFrame, prices: dict[str, pd.DataFrame], limit_move: float = 0.195) -> np.ndarray:
    """True for bets whose signal day closed at (or near) the daily price limit: no fill can be assumed."""
    out = np.zeros(len(bets), dtype=bool)
    for t, g in bets.groupby("ticker", sort=False):
        r = prices[t]["close"].pct_change(fill_method=None)
        out[np.flatnonzero(bets["ticker"].to_numpy() == t)] = (r.reindex(pd.DatetimeIndex(g["t0"])).abs()
                                                               >= limit_move).to_numpy()
    return out
