"""Performance statistics (AFML ch. 14).

Ported from afml-multi-stock-pipeline/src/backtesting.py with fixes:
- drawdown peak date is the high-water mark *before* the deepest trough
  (the old code returned the all-time high, which can come after the trough);
- the deflated Sharpe ratio accepts the Sharpe ratios of all trials, so the
  variance across trials is measured instead of approximated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER_GAMMA = 0.5772156649015329


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    sd = returns.std()
    return float(returns.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else 0.0


def prob_sharpe_ratio(returns: pd.Series, sr_benchmark: float = 0.0) -> float:
    """PSR: probability that the true (per-period) Sharpe exceeds sr_benchmark."""
    sd = returns.std()
    sr = returns.mean() / sd if sd > 0 else 0.0
    n = len(returns)
    skew = float(returns.skew())
    kurt = float(returns.kurtosis()) + 3.0
    den = np.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return float(norm.cdf((sr - sr_benchmark) * np.sqrt(n - 1) / den))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum of n_trials Sharpe ratios under the null (per-period units)."""
    n = max(int(n_trials), 2)
    return float(np.sqrt(var_sr) * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n)
                                    + EULER_GAMMA * norm.ppf(1 - 1 / (n * np.e))))


def deflated_sharpe_ratio(returns: pd.Series, n_trials: int,
                          trial_sharpes: np.ndarray | None = None) -> float:
    """DSR = PSR against the Sharpe ratio expected from the best of n_trials pure-noise strategies.

    trial_sharpes: per-period Sharpe ratios of every configuration tried. If omitted,
    the variance is approximated by the sampling variance of this strategy's Sharpe
    (optimistic when the trials differ a lot).
    """
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        var_sr = float(np.var(trial_sharpes, ddof=1))
    else:
        sd = returns.std()
        sr = returns.mean() / sd if sd > 0 else 0.0
        skew, kurt = float(returns.skew()), float(returns.kurtosis()) + 3.0
        var_sr = max(1e-12, (1 - skew * sr + (kurt - 1) / 4 * sr ** 2) / max(len(returns) - 1, 1))
    return prob_sharpe_ratio(returns, expected_max_sharpe(n_trials, var_sr))


def drawdown(returns: pd.Series) -> pd.Series:
    eq = (1 + returns).cumprod()
    return eq / eq.cummax() - 1.0


def max_drawdown_info(returns: pd.Series) -> dict:
    """Deepest drawdown, the peak before it, its trough, and longest time under water (trading days)."""
    eq = (1 + returns).cumprod()
    dd = eq / eq.cummax() - 1.0
    trough = dd.idxmin()
    peak = eq.loc[:trough].idxmax()
    under = (dd < -1e-12).astype(int).to_numpy()
    longest = run = 0
    for u in under:
        run = run + 1 if u else 0
        longest = max(longest, run)
    return {"max_dd": float(-dd.min()), "peak": peak, "trough": trough, "max_tuw_days": int(longest)}


def profit_factor(x: pd.Series) -> float:
    """Gross gains / gross losses. inf if there are gains and no losses; nan if empty."""
    x = pd.Series(x).dropna()
    gains, losses = x[x > 0].sum(), -x[x < 0].sum()
    if len(x) == 0 or (gains == 0 and losses == 0):
        return float("nan")
    return float(gains / losses) if losses > 0 else float("inf")


def hit_ratio(returns: pd.Series) -> float:
    active = returns[returns != 0]
    return float((active > 0).mean()) if len(active) else float("nan")


def cagr(returns: pd.Series, periods_per_year: int = 252) -> float:
    eq = float((1 + returns).prod())
    years = len(returns) / periods_per_year
    return eq ** (1 / years) - 1 if years > 0 and eq > 0 else float("nan")


def summary(returns: pd.Series, n_trials: int = 1, trial_sharpes: np.ndarray | None = None,
            periods_per_year: int = 252) -> pd.Series:
    """One-line performance summary of a daily net-return series."""
    dd = max_drawdown_info(returns)
    return pd.Series({
        "start": returns.index.min(), "end": returns.index.max(), "days": len(returns),
        "CAGR": cagr(returns, periods_per_year),
        "ann_vol": float(returns.std() * np.sqrt(periods_per_year)),
        "Sharpe": sharpe_ratio(returns, periods_per_year),
        "PSR": prob_sharpe_ratio(returns),
        "DSR": deflated_sharpe_ratio(returns, n_trials, trial_sharpes),
        "n_trials": n_trials,
        "max_DD": dd["max_dd"], "max_TuW_days": dd["max_tuw_days"],
        "hit_ratio": hit_ratio(returns), "profit_factor": profit_factor(returns),
    })
