"""Explosiveness (bubble) tests, AFML ch. 17, as regime features.

The ADF regression core is ported from the team's AFML-Validation-Pipeline
(Youssef Othman, branch Complete-AFML-Pipeline, src/structural_breaks.py):

    dy_t = a + b * y_{t-1} + sum_j g_j * dy_{t-j} + e_t,   right-tailed test on b

Change for real-time use: that version computed the ADF statistic on an expanding
window anchored at the first observation. Here `bsadf` follows AFML Snippet 17.1:
for each date t, the supremum of ADF statistics over windows that END at t and
start anywhere between t - max_window and t - min_window. It responds to a bubble
that started recently, uses only data up to t, and the capped look-back keeps it
affordable on a panel of stocks.

On EGX30 (2006-2026) it exceeds 2 in Oct 2008, Mar 2020 and Dec 2022: it reacts to
accelerating moves in either direction (crashes as well as bubbles), so it is used as
a market-instability feature, not as a pure bubble flag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def adf_tstat(y: np.ndarray, lags: int = 1) -> float:
    """t-statistic on y_{t-1} in the ADF regression with constant and `lags` lagged differences."""
    dy = np.diff(y)
    n = len(dy)
    if n < lags + 3:
        return np.nan
    dep = dy[lags:]
    cols = [np.ones(len(dep)), y[lags:-1]]
    for j in range(1, lags + 1):
        cols.append(dy[lags - j:n - j])
    X = np.column_stack(cols)
    k = X.shape[1]
    if len(dep) <= k + 1:
        return np.nan
    beta, _, rank, _ = np.linalg.lstsq(X, dep, rcond=None)
    if rank < k:
        return np.nan
    resid = dep - X @ beta
    s2 = resid @ resid / (len(dep) - k)
    try:
        se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    except np.linalg.LinAlgError:
        return np.nan
    return float(beta[1] / se) if se > 0 else np.nan


def bsadf(log_price: pd.Series, dates=None, min_window: int = 63, max_window: int = 252,
          step: int = 5, lags: int = 1) -> pd.Series:
    """Backward SADF: sup over start points of the ADF t-stat on windows ending at each date.

    dates: evaluate only these dates (e.g. event dates); default = every date.
    Windows contain only data up to and including the date (causal).
    """
    y = log_price.to_numpy(dtype=float)
    idx = log_price.index
    pos = np.arange(len(y)) if dates is None else idx.get_indexer(pd.DatetimeIndex(dates))
    out = np.full(len(pos), np.nan)
    for k, t in enumerate(pos):
        if t < 0 or t + 1 < min_window:
            continue
        best = -np.inf
        for length in range(min_window, min(max_window, t + 1) + 1, step):
            w = y[t + 1 - length:t + 1]
            if np.isnan(w).any():
                continue
            s = adf_tstat(w, lags)
            if not np.isnan(s) and s > best:
                best = s
        out[k] = best if best > -np.inf else np.nan
    return pd.Series(out, index=idx[pos[pos >= 0]] if dates is not None else idx, name="bsadf")
