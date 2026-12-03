"""Per-ticker technical, volatility, liquidity, microstructure and entropy features.

Ported from afml-multi-stock-pipeline/src/features.py (lowercase OHLCV columns,
one function per ticker). Every value at date t uses data up to the close of t only.
Microstructure measures are daily-bar approximations of AFML ch. 19 quantities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def momentum_features(close: pd.Series) -> pd.DataFrame:
    f = pd.DataFrame(index=close.index)
    lc = np.log(close)
    for d in (5, 10, 20, 60):
        f[f"ret_{d}d"] = lc - lc.shift(d)
    f["momentum_12_1"] = (lc - lc.shift(252)) - (lc - lc.shift(21))
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi_14"] = 100.0 - 100.0 / (1.0 + up / down.replace(0, np.nan))
    f["px_to_sma200"] = close / close.rolling(200, min_periods=200).mean() - 1.0
    return f


def volatility_features(close: pd.Series) -> pd.DataFrame:
    f = pd.DataFrame(index=close.index)
    r = np.log(close).diff()
    for d in (20, 50):
        f[f"vol_{d}d"] = r.rolling(d).std() * np.sqrt(252)
    f["vol_ratio_20_50"] = f["vol_20d"] / f["vol_50d"]
    return f


def liquidity_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    value = (df["close"] * df["volume"]).replace(0, np.nan)
    f["log_value_traded_20d"] = np.log(value.rolling(20, min_periods=10).median())
    f["volume_ratio"] = df["volume"] / df["volume"].rolling(20).mean().replace(0, np.nan)
    f["zero_volume_share_60d"] = (df["volume"] == 0).astype(float).rolling(60).mean()
    return f


def microstructure_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    high, low, close = df["high"], df["low"], df["close"]
    hl = np.log(high / low) ** 2
    beta = hl + hl.shift(1)
    gamma = np.log(np.maximum(high, high.shift(1)) / np.minimum(low, low.shift(1))) ** 2
    den = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / den - np.sqrt(gamma / den)
    f["corwin_schultz_spread"] = (2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))).clip(lower=0.0)
    f["bekker_parkinson_vol"] = hl / (4 * np.log(2))
    r = np.log(close).diff().abs()
    f["amihud_illiquidity"] = (r / (close * df["volume"]).replace(0, np.nan)).rolling(20).mean()
    dp = close.diff()
    f["roll_spread"] = 2 * np.sqrt(np.maximum(0, -dp.rolling(20).cov(dp.shift(1))))
    return f


def lempel_ziv_complexity(bits, normalize: bool = False) -> float:
    """LZ-76 complexity of a binary sequence (Kaspar & Schuster 1987); '0010' -> 3."""
    s = "".join(str(int(x)) for x in bits)
    n = len(s)
    if n == 0:
        return 0.0
    i, c, u, v, vmax = 0, 1, 1, 1, 1
    while u + i <= n:
        if s[i + u - 1] == s[v + u - 1]:
            u += 1
            if v + u > n:
                c += 1
                break
        else:
            vmax = max(vmax, u)
            i += 1
            if i == v:
                c += 1
                v += vmax
                if v + 1 > n:
                    break
                i, u, vmax = 0, 1, 1
            else:
                u = 1
    if normalize and n > 1:
        return c / (n / np.log2(n))
    return float(c)


def entropy_features(close: pd.Series, window: int = 50) -> pd.DataFrame:
    f = pd.DataFrame(index=close.index)
    r = np.log(close).diff()

    def shannon(x):
        x = x[~np.isnan(x)]
        if len(x) == 0:
            return np.nan
        hist, _ = np.histogram(x, bins=10)
        p = hist[hist > 0] / hist.sum()
        return float(-(p * np.log(p)).sum())

    f["shannon_entropy"] = r.rolling(window).apply(shannon, raw=True)
    signs = pd.Series((r > 0).astype(int), index=close.index)
    f["lempel_ziv"] = signs.rolling(window).apply(lambda x: lempel_ziv_complexity(x, True), raw=True)
    return f


def ticker_features(df: pd.DataFrame, include_entropy: bool = True) -> pd.DataFrame:
    """All per-ticker features on the ticker's own calendar."""
    parts = [momentum_features(df["close"]), volatility_features(df["close"]),
             liquidity_features(df), microstructure_features(df)]
    if include_entropy:
        parts.append(entropy_features(df["close"]))
    return pd.concat(parts, axis=1)


def event_features(prices: dict[str, pd.DataFrame], events: pd.DataFrame,
                   include_entropy: bool = True) -> pd.DataFrame:
    """Feature rows for each event, taken at the event date t0 (known at that close)."""
    rows = []
    for ticker, g in events.groupby("ticker", sort=False):
        f = ticker_features(prices[ticker], include_entropy)
        rows.append(f.reindex(pd.DatetimeIndex(g["t0"])).set_index(g.index))
    return pd.concat(rows).reindex(events.index)
