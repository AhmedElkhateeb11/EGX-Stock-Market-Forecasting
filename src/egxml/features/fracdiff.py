"""Fixed-width fractional differentiation (AFML ch. 5, Snippets 5.1-5.4).

Ported unchanged in logic from afml-multi-stock-pipeline/src/fracdiff.py (plotting removed).
Choose d on TRAINING data only, then apply that d to the full series: fracdiff at t
uses only X_t ... X_{t-K}, so applying it is causal, but choosing d on all data is not.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


def get_weights_ffd(d: float, threshold: float = 1e-5) -> np.ndarray:
    """Binomial weights w_k = -w_{k-1}(d-k+1)/k, kept while |w_k| >= threshold. Oldest-first order."""
    w = [1.0]
    k = 1
    while True:
        w_k = -w[-1] * (d - k + 1) / k
        if abs(w_k) < threshold:
            break
        w.append(w_k)
        k += 1
    return np.array(w[::-1])


def frac_diff_ffd(series: pd.Series, d: float, threshold: float = 1e-5) -> pd.Series:
    """X~_t = sum_k w_k X_{t-k} over a fixed window; output starts once the window is full."""
    w = get_weights_ffd(d, threshold)
    s = series.ffill().dropna()
    if len(s) < len(w):
        return pd.Series(dtype=float, name=f"fracdiff_d{d:.2f}")
    res = np.convolve(s.to_numpy(dtype=float), w[::-1], mode="valid")
    return pd.Series(res, index=s.index[len(w) - 1:], name=f"fracdiff_d{d:.2f}")


def find_min_d(series: pd.Series, d_grid=np.arange(0.0, 1.05, 0.05), threshold: float = 1e-5,
               p_value: float = 0.05, min_corr: float = 0.9) -> dict:
    """Smallest d whose FFD series is stationary (ADF p < p_value) while corr with the original >= min_corr.

    Fallbacks: the stationary d with the highest correlation; else d = 1.
    """
    rows = []
    for d in d_grid:
        s = frac_diff_ffd(series, float(d), threshold)
        if len(s) < 30:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = adfuller(s, maxlag=1, regression="c", autolag=None)[1]
        rows.append({"d": round(float(d), 2), "p_value": float(p),
                     "corr": float(np.corrcoef(s, series.loc[s.index])[0, 1])})
    sweep = pd.DataFrame(rows).set_index("d") if rows else pd.DataFrame(columns=["p_value", "corr"])
    stat = sweep["p_value"] < p_value
    both = stat & (sweep["corr"] >= min_corr)
    if both.any():
        d_star, rule = float(sweep.index[both].min()), "strict"
    elif stat.any():
        d_star, rule = float(sweep.loc[stat, "corr"].idxmax()), "fallback"
    else:
        d_star, rule = 1.0, "hard_fallback"
    return {"d_star": d_star, "rule": rule, "sweep": sweep}
