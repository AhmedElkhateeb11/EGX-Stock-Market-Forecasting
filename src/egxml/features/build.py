"""Assemble the event feature matrix: one row per event, every value known at the close of t0.

Families (FeatureMatrix.families) so that importance and ablations can work on groups:
  afml    per-stock technical, volatility, liquidity, microstructure and entropy
          features (features/technical.py) and fractionally differenced log price
  regime  market and currency regime (features/market.py) plus the stock's own
          backward sup-ADF statistic
  alpha   the 101 Formulaic Alphas (alphas/), one column each

Overflow guard: values with |x| > MAX_ABS are set to missing. Only alpha 84 hits this on
EGX: its exponent is a 5-day price change in EGP, so ranks below 1 raised to powers of
several hundred overflow (36 of 44,965 development events).

Fractional differencing: d is chosen per stock on its first `fracdiff_burn_in` bars
only, and the feature is left missing for events inside that window, so the choice
of d never uses data from after an event.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..alphas.engine import event_alpha_features
from .fracdiff import find_min_d, frac_diff_ffd
from .structural_breaks import bsadf
from .technical import event_features


MAX_ABS = 1e10


def mask_extremes(X: pd.DataFrame, max_abs: float = MAX_ABS) -> tuple[pd.DataFrame, pd.Series]:
    """Infinite or overflowing values -> NaN; returns the cleaned matrix and the count per column."""
    X = X.replace([np.inf, -np.inf], np.nan)
    big = X.abs() > max_abs
    return X.mask(big), big.sum()[lambda s: s > 0]


@dataclass
class FeatureMatrix:
    X: pd.DataFrame
    families: dict[str, list[str]] = field(default_factory=dict)
    fracdiff_d: pd.DataFrame | None = None

    def columns(self, *families: str) -> list[str]:
        return [c for f in families for c in self.families.get(f, [])]


def fracdiff_event_feature(prices: dict[str, pd.DataFrame], events: pd.DataFrame,
                           burn_in: int = 750, threshold: float = 1e-4) -> tuple[pd.Series, pd.DataFrame]:
    """FFD of log close at each event's t0, d chosen on each stock's first `burn_in` bars."""
    out = pd.Series(np.nan, index=events.index, name="fracdiff")
    rows = []
    for ticker, g in events.groupby("ticker", sort=False):
        lp = np.log(prices[ticker]["close"].dropna())
        if len(lp) <= burn_in:
            continue
        fit = find_min_d(lp.iloc[:burn_in], threshold=threshold)
        d = fit["d_star"]
        ffd = frac_diff_ffd(lp, d, threshold)
        cutoff = lp.index[burn_in - 1]
        t0 = pd.DatetimeIndex(g["t0"])
        vals = ffd.reindex(t0).to_numpy(dtype=float, copy=True)
        vals[np.asarray(t0 <= cutoff)] = np.nan
        out.loc[g.index] = vals
        rows.append({"ticker": ticker, "d": d, "rule": fit["rule"], "fit_end": cutoff})
    return out, pd.DataFrame(rows)


def stock_bsadf_feature(prices: dict[str, pd.DataFrame], events: pd.DataFrame, step: int = 10,
                        min_window: int = 63, max_window: int = 252) -> pd.Series:
    out = pd.Series(np.nan, index=events.index, name="stock_bsadf")
    for ticker, g in events.groupby("ticker", sort=False):
        lp = np.log(prices[ticker]["close"].dropna())
        t0 = pd.DatetimeIndex(g["t0"])
        ok = t0.isin(lp.index)
        if ok.any():
            b = bsadf(lp, dates=t0[ok], min_window=min_window, max_window=max_window, step=step)
            out.loc[g.index[ok]] = b.to_numpy()
    return out


def build_event_features(prices: dict[str, pd.DataFrame], events: pd.DataFrame,
                         market: pd.DataFrame | None = None,
                         alpha_panels: dict[str, pd.DataFrame] | None = None,
                         include_entropy: bool = True, fracdiff_burn_in: int = 750,
                         bsadf_step: int = 10) -> FeatureMatrix:
    """Feature matrix aligned to events.index (events need ticker and t0 columns)."""
    tech = event_features(prices, events, include_entropy=include_entropy)
    fd, fd_info = fracdiff_event_feature(prices, events, burn_in=fracdiff_burn_in)
    afml = tech.join(fd)
    afml = afml.drop(columns=[c for c in ("close", "volume") if c in afml.columns])

    regime = pd.DataFrame({"stock_bsadf": stock_bsadf_feature(prices, events, step=bsadf_step)},
                          index=events.index)
    if market is not None:
        m = market.reindex(pd.DatetimeIndex(events["t0"]))
        m.index = events.index
        regime = regime.join(m)

    parts = [afml, regime]
    fam = {"afml": list(afml.columns), "regime": list(regime.columns)}
    if alpha_panels:
        al = event_alpha_features(alpha_panels, events)
        parts.append(al)
        fam["alpha"] = list(al.columns)
    X, _ = mask_extremes(pd.concat(parts, axis=1))
    return FeatureMatrix(X=X, families=fam, fracdiff_d=fd_info)
