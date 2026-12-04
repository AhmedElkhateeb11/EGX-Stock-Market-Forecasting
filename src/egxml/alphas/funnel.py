"""Alpha selection funnel (as in the course paper: 101 -> NaN -> constant -> redundancy -> ADF cap).

Difference from the course version: every statistic is computed on DEVELOPMENT events
only (events whose exit is before the locked holdout), so the choice of features
never sees the holdout period.

Stages
1. NaN rate on development events above max_nan -> out
2. (near-)constant columns -> out
3. redundancy: for every pair with |Spearman rho| > max_corr keep the more stationary
   one, greedy from the strongest pair
4. ADF budget: keep the `budget` most stationary survivors

"More stationary" = more negative median ADF test statistic. The course version ranked
by p-value, but on 14 years of daily data almost every alpha has p ~ 0 (99 of 100 on
EGX), so a p-value ranking is all ties and the "top 33" became simply the first 33 by
name. The statistic keeps the same idea without the ties. ADF still says little about
whether an alpha is USEFUL; that is judged later, inside the purged CV (MDA / SFI).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


def median_adf(panel: pd.DataFrame, max_tickers: int = 25, min_obs: int = 250, seed: int = 0) -> tuple[float, float]:
    """Median ADF statistic and median p-value of an alpha's time series across (a sample of) tickers."""
    rng = np.random.default_rng(seed)
    cols = list(panel.columns)
    if len(cols) > max_tickers:
        cols = list(rng.choice(cols, max_tickers, replace=False))
    stats, ps = [], []
    for c in cols:
        s = panel[c].dropna()
        if len(s) >= min_obs and s.std() > 0:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = adfuller(s.to_numpy(), maxlag=1, regression="c", autolag=None)
                stats.append(res[0])
                ps.append(res[1])
            except Exception:  # noqa: BLE001
                continue
    if not ps:
        return np.nan, np.nan
    return float(np.median(stats)), float(np.median(ps))


def median_adf_pvalue(panel: pd.DataFrame, **kw) -> float:
    return median_adf(panel, **kw)[1]


def select_alphas(X_dev: pd.DataFrame, panels_dev: dict[str, pd.DataFrame], max_nan: float = 0.40,
                  max_corr: float = 0.85, budget: int = 33) -> tuple[list[str], pd.DataFrame]:
    """Return (selected alpha names, one row per alpha saying where it left the funnel)."""
    log = pd.DataFrame(index=X_dev.columns, columns=["nan_rate", "adf_stat", "adf_p", "stage_removed", "reason"],
                       dtype=object)
    log["nan_rate"] = X_dev.isna().mean()
    alive = list(X_dev.columns)

    out = [a for a in alive if log.at[a, "nan_rate"] > max_nan]
    log.loc[out, ["stage_removed", "reason"]] = ["1 NaN rate", f"> {max_nan:.0%} missing"]
    alive = [a for a in alive if a not in out]

    out = [a for a in alive if X_dev[a].nunique(dropna=True) <= 1 or X_dev[a].std(skipna=True) < 1e-12]
    log.loc[out, ["stage_removed", "reason"]] = ["2 constant", "no variation"]
    alive = [a for a in alive if a not in out]

    for a in alive:
        log.at[a, "adf_stat"], log.at[a, "adf_p"] = median_adf(panels_dev[a])
    adf = log.loc[alive, "adf_stat"].astype(float).fillna(np.inf)   # lower = more stationary

    corr = X_dev[alive].corr(method="spearman").abs()
    pairs = [(corr.iat[i, j], alive[i], alive[j]) for i in range(len(alive)) for j in range(i + 1, len(alive))
             if corr.iat[i, j] > max_corr]
    dropped = set()
    for rho, a, b in sorted(pairs, reverse=True):
        if a in dropped or b in dropped:
            continue
        loser, winner = (a, b) if adf[a] > adf[b] else (b, a)
        dropped.add(loser)
        log.loc[loser, ["stage_removed", "reason"]] = ["3 redundant", f"|rho|={rho:.2f} with {winner}"]
    alive = [a for a in alive if a not in dropped]

    ranked = adf[alive].sort_values(kind="stable")
    keep = list(ranked.index[:budget])
    for a in ranked.index[budget:]:
        log.loc[a, ["stage_removed", "reason"]] = ["4 ADF budget", f"ADF stat={adf[a]:.1f} outside top {budget}"]
    log.loc[keep, "stage_removed"] = "selected"
    return keep, log
