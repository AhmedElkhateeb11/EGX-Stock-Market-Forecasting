"""Operators of '101 Formulaic Alphas' (Kakushadze 2016, section A.1), on wide panels.

Every input is a DataFrame indexed by trading date with one column per ticker
(or a scalar). Two kinds of operator:

- cross-sectional (rank, scale, indneutralize): computed within ONE date, across
  the tickers that have a value that day; never across dates, so they cannot see
  the future;
- time-series (delay, delta, ts_*, sum, product, stddev, correlation, covariance,
  decay_linear): computed down each column over the last d rows, the current row
  included. A window that contains any NaN gives NaN (strict), so a stock that was
  suspended never mixes values across the gap without saying so.

Interpretation choices where the paper is not explicit:
- non-integer windows d are floored, windows below 1 become 1 (paper: "floor(d)");
- ts_rank returns the percentile rank of today's value inside its window, in (0, 1];
- ts_argmax / ts_argmin return the position of the extreme in the window counted
  from the oldest day, 1..d (ties: the most recent occurrence);
- decay_linear gives weight d to today, d-1 to yesterday, ..., 1 to the oldest,
  normalised to sum to 1;
- rank is the cross-sectional percentile rank with ties averaged, in (0, 1];
- min/max with an integer second argument are ts_min/ts_max (the paper's
  definition); with two panels they are element-wise;
- correlation over a window where either input is constant is set to 0, not NaN;
- every operator that depends on ties or order (rank, ts_rank, ts_argmax, ts_argmin and
  comparisons) first rounds its input to 10 significant digits (snap). Without this,
  values that are equal in exact arithmetic differ in the 16th digit depending on the
  memory layout of the array (e.g. how many stocks are in the panel), and ties are
  broken differently: the Phase B audit (check F4) caught alphas 69, 76, 88, 92 and 98
  changing when the panel was cut at an earlier date, with identical inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

Panel = pd.DataFrame


def _d(d) -> int:
    return max(1, int(np.floor(d)))


def snap(a, digits: int = 10, zero: float = 1e-12):
    """Round to `digits` significant digits and set |x| < zero to 0 (NaN kept), so ties survive
    floating-point noise (e.g. a difference that is 0 in exact arithmetic but 1e-17 in floats)."""
    if isinstance(a, pd.DataFrame):
        return pd.DataFrame(snap(a.to_numpy(dtype=float), digits), index=a.index, columns=a.columns)
    v = np.asarray(a, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.floor(np.log10(np.abs(v)))
        mag = np.where(np.isfinite(mag), mag, 0.0)
        step = np.power(10.0, mag - (digits - 1))
        out = np.round(v / step) * step
    out = np.where(np.isfinite(v) & (v != 0), out, v)
    return np.where(np.abs(np.nan_to_num(v, nan=1.0)) < zero, 0.0, out)


def _clean(x: Panel) -> Panel:
    return x.replace([np.inf, -np.inf], np.nan)


def _windowed(x: Panel, d: int, fn) -> Panel:
    """Apply fn to a (T-d+1, N, d) array of full windows; rows before the first full window are NaN."""
    a = x.to_numpy(dtype=float)
    out = np.full(a.shape, np.nan)
    if d <= a.shape[0]:
        win = sliding_window_view(a, d, axis=0)  # (T-d+1, N, d), last element = current row
        res = np.asarray(fn(win), dtype=float)
        res[np.isnan(win).any(axis=-1)] = np.nan
        out[d - 1:] = res
    return pd.DataFrame(out, index=x.index, columns=x.columns)


# --------------------------------------------------------------------------- elementwise
def sign(x):
    return np.sign(x)


def log(x):
    return _clean(np.log(x.where(x > 0)))


def signedpower(x, a):
    return np.sign(x) * np.abs(x) ** a


def where(cond: Panel, a, b) -> Panel:
    """The paper's ternary 'cond ? a : b'. NaN where cond is NaN."""
    shape_like = cond if isinstance(cond, pd.DataFrame) else (a if isinstance(a, pd.DataFrame) else b)
    av = a.to_numpy(dtype=float) if isinstance(a, pd.DataFrame) else np.full(shape_like.shape, float(a))
    bv = b.to_numpy(dtype=float) if isinstance(b, pd.DataFrame) else np.full(shape_like.shape, float(b))
    c = cond.to_numpy()
    valid = ~pd.isna(c)
    out = np.where(valid & (c == True), av, bv)  # noqa: E712
    out = np.where(valid, out, np.nan)
    return pd.DataFrame(out, index=shape_like.index, columns=shape_like.columns)


def as_float(cond: Panel) -> Panel:
    """Booleans used in arithmetic (the paper adds comparisons): True=1, False=0, unknown=NaN."""
    return cond.astype(float)


def compare(op: str, x, y) -> Panel:
    """x <op> y with NaN where either side is NaN (pandas would return False)."""
    xv = snap(x.to_numpy(dtype=float)) if isinstance(x, pd.DataFrame) else snap(x)
    yv = snap(y.to_numpy(dtype=float)) if isinstance(y, pd.DataFrame) else snap(y)
    ref = x if isinstance(x, pd.DataFrame) else y
    with np.errstate(invalid="ignore"):
        r = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal,
             "==": np.equal, "!=": np.not_equal}[op](xv, yv).astype(object)
    nan = np.isnan(xv) if np.ndim(xv) else np.zeros(ref.shape, bool)
    nan = nan | (np.isnan(yv) if np.ndim(yv) else np.zeros(ref.shape, bool))
    r[nan] = np.nan
    return pd.DataFrame(r, index=ref.index, columns=ref.columns)


# --------------------------------------------------------------------------- cross-sectional
def rank(x: Panel) -> Panel:
    return snap(x).rank(axis=1, pct=True, method="average")


def scale(x: Panel, a: float = 1.0) -> Panel:
    """Rescale each date so that sum(|x|) = a."""
    s = x.abs().sum(axis=1).replace(0, np.nan)
    return x.mul(a / s, axis=0)


def indneutralize(x: Panel, groups: pd.Series) -> Panel:
    """Subtract, on each date, the mean of the ticker's group (groups: ticker -> group label).

    The group mean is summed in extended precision and then rounded, so it does not
    depend on how many (empty) columns the panel holds: a float64 sum's rounding
    depends on the order and grouping of the terms, and the audit (check F4) showed
    that this tiny difference, amplified by a rolling correlation, changed alpha 67.
    """
    g = groups.reindex(x.columns)
    out = x.copy()
    for label in g.dropna().unique():
        cols = g.index[g == label]
        v = x[cols].to_numpy(dtype=np.longdouble)
        n = (~np.isnan(v)).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = (np.nansum(v, axis=1) / n).astype(float)
        out[cols] = x[cols].sub(m, axis=0)
    out[g.index[g.isna()]] = np.nan
    return out


# --------------------------------------------------------------------------- time-series
def delay(x: Panel, d) -> Panel:
    return x.shift(_d(d))


def delta(x: Panel, d) -> Panel:
    return x - x.shift(_d(d))


def ts_sum(x: Panel, d) -> Panel:
    return x.rolling(_d(d), min_periods=_d(d)).sum()


def ts_product(x: Panel, d) -> Panel:
    return _windowed(x, _d(d), lambda w: np.prod(w, axis=-1))


def stddev(x: Panel, d) -> Panel:
    return x.rolling(_d(d), min_periods=_d(d)).std(ddof=1)


def ts_min(x: Panel, d) -> Panel:
    return x.rolling(_d(d), min_periods=_d(d)).min()


def ts_max(x: Panel, d) -> Panel:
    return x.rolling(_d(d), min_periods=_d(d)).max()


def ts_argmax(x: Panel, d) -> Panel:
    d = _d(d)
    return _windowed(snap(x), d, lambda w: d - np.argmax(w[..., ::-1], axis=-1))


def ts_argmin(x: Panel, d) -> Panel:
    d = _d(d)
    return _windowed(snap(x), d, lambda w: d - np.argmin(w[..., ::-1], axis=-1))


def ts_rank(x: Panel, d) -> Panel:
    d = _d(d)

    def fn(w):
        last = w[..., -1:]
        below = (w < last).sum(axis=-1)
        equal = (w == last).sum(axis=-1)
        return (below + (equal + 1) / 2.0) / d   # average rank of the last value, as a fraction of d
    return _windowed(snap(x), d, fn)


def decay_linear(x: Panel, d) -> Panel:
    d = _d(d)
    w = np.arange(1, d + 1, dtype=float)
    w /= w.sum()
    return _windowed(x, d, lambda win: win @ w)


def _constant_window(x: Panel, d: int) -> Panel:
    """True where the full d-day window holds one repeated value (exact test via max == min)."""
    r = x.rolling(d, min_periods=d)
    return r.max() == r.min()


def correlation(x: Panel, y: Panel, d) -> Panel:
    """Rolling Pearson correlation over d days.

    If either input is constant over a complete window the correlation is undefined;
    we set it to 0 ("no co-movement"). This happens often with rank inputs, because a
    stock's cross-sectional rank of e.g. its price level barely moves for weeks; leaving
    it NaN would poison every alpha built on top through the strict-NaN windows.
    Values are clipped to [-1, 1] to remove floating-point overshoot.
    """
    d = _d(d)
    if isinstance(y, (int, float)):
        y = x * 0 + y
    y = y.reindex_like(x)
    c = _clean(x.rolling(d, min_periods=d).corr(y)).clip(-1, 1)
    const = _constant_window(x, d) | _constant_window(y, d)
    complete = x.notna().rolling(d).sum().eq(d) & y.notna().rolling(d).sum().eq(d)
    return c.mask(const & complete, 0.0)


def covariance(x: Panel, y: Panel, d) -> Panel:
    d = _d(d)
    return x.rolling(d, min_periods=d).cov(y)


def ts_minmax(x, y, fn):
    """min/max as the paper uses them: integer second argument -> time series; panel -> element-wise."""
    if isinstance(y, (int, float, np.integer, np.floating)) and not isinstance(x, (int, float)):
        return (ts_min if fn is np.minimum else ts_max)(x, y)
    return fn(x, y)


def min_(x, y):
    return ts_minmax(x, y, np.minimum)


def max_(x, y):
    return ts_minmax(x, y, np.maximum)
