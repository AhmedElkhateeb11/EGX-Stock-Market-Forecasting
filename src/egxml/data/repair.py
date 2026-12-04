"""Repair impossible daily moves in TradingView EGX history.

Audit of the 4 Dec 2026 cache (270 EGX stocks):
- 451 one-day moves beyond what EGX price limits allow, in 135 stocks;
- 205 were permanent level shifts (unadjusted splits / par-value changes,
  e.g. 1,000 -> 10 after a suspension), 132 were one- to three-day spikes that
  reverted (bad prints, almost all in very thin stocks), 114 were mixed;
- small bonus issues show no excess at their characteristic ratios
  (x0.833, x0.909), so TradingView already adjusts routine bonus shares.

Rule for every move with |log return| > `max_log_move` (default: beyond about
+30% / -23%, outside EGX's +/-20% daily limit):
1. spike: the price comes back within `revert_tol` of the pre-move level within
   `max_spike_days` days -> those days are bad prints: set to NaN and forward-filled
   (treated as "no trade at a new price"), volume kept;
2. level shift: otherwise -> an unadjusted corporate action: all earlier prices are
   multiplied by the move's ratio and earlier volumes divided by it, so that
   day's return becomes 0 and the share count is consistent.

A genuine huge move (e.g. on re-listing after a long suspension) is also zeroed by
rule 2. That is deliberate: such a move cannot be traded by a model anyway, and
keeping it would dominate any backtest. Every repair is logged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_COLS = ["open", "high", "low", "close"]


def repair_series(df: pd.DataFrame, max_log_move: float = np.log(1.30), max_spike_days: int = 3,
                  revert_tol: float = 0.10, max_passes: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (repaired frame, log of repairs). The input frame is not modified."""
    df = df.copy()
    cols = [c for c in PRICE_COLS if c in df.columns]
    log = []
    for _ in range(max_passes):
        c = df["close"].to_numpy(dtype=float)
        lr = np.diff(np.log(c))
        jumps = np.flatnonzero(np.abs(lr) > max_log_move) + 1
        if jumps.size == 0:
            break
        i = int(jumps[0])
        prev = c[i - 1]
        kind = None
        for k in range(1, max_spike_days + 1):
            if i + k < len(c) and abs(np.log(c[i + k] / prev)) < revert_tol:
                kind = "spike"
                df.iloc[i:i + k, [df.columns.get_loc(x) for x in cols]] = np.nan
                df[cols] = df[cols].ffill()
                log.append({"date": df.index[i], "kind": "spike", "ratio": c[i] / prev, "days": k})
                break
        if kind is None:
            ratio = c[i] / prev
            before = df.index < df.index[i]
            df.loc[before, cols] = df.loc[before, cols] * ratio
            if "volume" in df.columns:
                df.loc[before, "volume"] = df.loc[before, "volume"] / ratio
            log.append({"date": df.index[i], "kind": "level_shift", "ratio": ratio, "days": 1})
    # keep bars internally consistent after repairs
    if {"open", "high", "low", "close"} <= set(df.columns):
        df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
        df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    return df, pd.DataFrame(log, columns=["date", "kind", "ratio", "days"])


def repair_panel(prices: dict[str, pd.DataFrame], **kw) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Repair every series; returns repaired prices and one log table with a ticker column."""
    out, logs = {}, []
    for t, df in prices.items():
        out[t], lg = repair_series(df, **kw)
        if len(lg):
            logs.append(lg.assign(ticker=t))
    log = pd.concat(logs, ignore_index=True) if logs else pd.DataFrame(columns=["date", "kind", "ratio", "days", "ticker"])
    return out, log[["ticker", "date", "kind", "ratio", "days"]]
