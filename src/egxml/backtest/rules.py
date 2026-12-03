"""Rule-based baselines: buy & hold, SMA200 trend filter, breakout, RSI(2) mean reversion.

Ported from the SMA200 profit-factor study (sma200_core.py, 22 Nov 2026).
Execution convention used everywhere in egxml: a signal computed at the close of
day s is traded at the OPEN of day s+1 (or the close of s+1 if no open is available).
Long-only, because short selling on EGX was not live for most of the history.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 2) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    out = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return out.where(dn != 0, 100.0)


def state_machine(entry: pd.Series, exit_: pd.Series) -> pd.Series:
    """1 from an entry signal until the next exit signal (both evaluated at the close)."""
    pos = np.zeros(len(entry))
    held = 0.0
    e, x = entry.to_numpy(), exit_.to_numpy()
    for i in range(len(pos)):
        if held == 0 and e[i]:
            held = 1.0
        elif held == 1 and x[i]:
            held = 0.0
        pos[i] = held
    return pd.Series(pos, index=entry.index)


def sma_regime(close: pd.Series, n: int = 200) -> pd.Series:
    """1 while the close is above its n-day SMA (0 during warm-up)."""
    return (close > sma(close, n)).astype(float)


def rule_signals(df: pd.DataFrame, sma_len: int = 200) -> dict[str, pd.Series]:
    """Base rule signals (0/1, known at the close), each with and without the SMA filter."""
    c = df["close"]
    regime = sma_regime(c, sma_len)
    base = {
        "buy_hold": pd.Series(1.0, index=c.index),
        "breakout_20_10": state_machine((c > c.rolling(20, min_periods=20).max().shift(1)).fillna(False),
                                        (c < c.rolling(10, min_periods=10).min().shift(1)).fillna(False)),
        "meanrev_rsi2": state_machine((rsi(c, 2) < 10).fillna(False), (c > sma(c, 5)).fillna(False)),
    }
    out = dict(base)
    out.update({f"{k}+sma{sma_len}": v * regime for k, v in base.items()})
    return out


def execution_price(df: pd.DataFrame) -> pd.Series:
    """Open if it is reliably available (> 95% of days), else close."""
    if "open" in df and df["open"].notna().mean() > 0.95:
        return df["open"].ffill()
    return df["close"].ffill()


def backtest_signal(df: pd.DataFrame, signal: pd.Series, cost_per_side: float,
                    start: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily P&L and trade list for a 0/1 signal on one instrument.

    Position over interval t (from P[t] to P[t+1]) is signal[t-1]; P = execution price.
    A cost of cost_per_side is charged on every unit change in position.
    """
    px = execution_price(df)
    r = px.shift(-1) / px - 1
    d = pd.DataFrame({"R": r, "pos": signal.shift(1).fillna(0.0)}).dropna(subset=["R"])
    if start is not None:
        d = d[d.index >= start]
    d["cost"] = d["pos"].diff().fillna(d["pos"]).abs() * cost_per_side
    d["net"] = d["pos"] * d["R"] - d["cost"]

    run_id = (d["pos"] != d["pos"].shift()).cumsum()
    held = d[d["pos"] > 0]
    trades = []
    for _, g in held.groupby(run_id[d["pos"] > 0]):
        gross = float(np.prod(1 + g["R"]) - 1)
        trades.append({"entry": g.index[0], "exit": g.index[-1], "days": len(g), "gross": gross,
                       "net": (1 + gross) * (1 - cost_per_side) ** 2 - 1})
    return d, pd.DataFrame(trades, columns=["entry", "exit", "days", "gross", "net"])
