"""Sample weights for overlapping labels (AFML ch. 4).

Ported from afml-multi-stock-pipeline/src/sample_weights.py with these changes:
- concurrency and uniqueness are computed per ticker on its own calendar, with
  a difference array instead of a Python loop over bars;
- return attribution follows AFML Snippet 4.10: w_i = |sum_{t in [t0,t1]} r_t / c_t|.
  The old version used |ret_i|, which ignores overlap;
- time decay follows AFML Snippet 4.11 (decay along cumulative uniqueness);
- the sequential-bootstrap draw probabilities are a separate function so they
  can be checked against the book's worked example (tests/test_weights.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _positions(close_index: pd.DatetimeIndex, t0: pd.Series, t1: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    a = close_index.get_indexer(pd.DatetimeIndex(t0))
    b = close_index.get_indexer(pd.DatetimeIndex(t1))
    if (a < 0).any() or (b < 0).any():
        raise ValueError("t0 and t1 must be dates on the ticker's own calendar")
    return a, b


def concurrency(close_index: pd.DatetimeIndex, t0: pd.Series, t1: pd.Series) -> pd.Series:
    """c_t = number of events whose [t0, t1] span covers bar t (AFML Snippet 4.1)."""
    a, b = _positions(close_index, t0, t1)
    diff = np.zeros(len(close_index) + 1)
    np.add.at(diff, a, 1)
    np.add.at(diff, b + 1, -1)
    return pd.Series(np.cumsum(diff[:-1]), index=close_index)


def ticker_weights(close: pd.Series, ev: pd.DataFrame) -> pd.DataFrame:
    """Average uniqueness and return-attribution weight for one ticker's events."""
    idx = close.index
    c = concurrency(idx, ev["t0"], ev["t1"]).to_numpy()
    a, b = _positions(idx, ev["t0"], ev["t1"])
    inv_c = np.where(c > 0, 1.0 / np.maximum(c, 1), 0.0)
    log_ret = np.log(close).diff().fillna(0.0).to_numpy()

    cum_inv = np.concatenate([[0.0], np.cumsum(inv_c)])
    cum_attr = np.concatenate([[0.0], np.cumsum(log_ret * inv_c)])
    n_bars = b - a + 1
    uniq = (cum_inv[b + 1] - cum_inv[a]) / n_bars
    # returns over the event's life start the bar after t0 (r_t covers t-1 -> t)
    attr = np.abs(cum_attr[b + 1] - cum_attr[a + 1])
    return pd.DataFrame({"uniqueness": uniq, "attribution": attr}, index=ev.index)


def time_decay(uniqueness: pd.Series, t0: pd.Series, c: float = 0.5) -> pd.Series:
    """Linear decay along cumulative uniqueness, oldest weight = c, newest = 1 (AFML Snippet 4.11).

    c in (0, 1]; c = 1 means no decay. Events are ordered by t0.
    """
    if not 0 < c <= 1:
        raise ValueError("time_decay c must be in (0, 1]")
    order = np.argsort(pd.DatetimeIndex(t0).values, kind="stable")
    cum = np.cumsum(uniqueness.to_numpy()[order])
    total = cum[-1] if len(cum) else 1.0
    slope = (1.0 - c) / total if total > 0 else 0.0
    d = 1.0 - slope * total + slope * cum
    out = np.empty_like(d)
    out[order] = d
    return pd.Series(out, index=uniqueness.index)


def panel_sample_weights(prices: dict[str, pd.DataFrame], events: pd.DataFrame,
                         decay_c: float = 0.5) -> pd.DataFrame:
    """Uniqueness, attribution, decay and final weight (mean 1) for an events table."""
    parts = [ticker_weights(prices[t]["close"], g) for t, g in events.groupby("ticker", sort=False)]
    w = pd.concat(parts).reindex(events.index)
    w["decay"] = time_decay(w["uniqueness"], events["t0"], decay_c)
    raw = w["attribution"] * w["decay"]
    w["weight"] = raw / raw.mean() if raw.mean() > 0 else 1.0
    return w


# --------------------------------------------------------------------------- sequential bootstrap
def indicator_matrix(bar_index: pd.Index, t0: pd.Series, t1: pd.Series) -> np.ndarray:
    """ind[t, i] = 1 if bar t lies in [t0_i, t1_i] (AFML Snippet 4.3)."""
    a = bar_index.get_indexer(pd.Index(t0))
    b = bar_index.get_indexer(pd.Index(t1))
    ind = np.zeros((len(bar_index), len(a)))
    for i, (s, e) in enumerate(zip(a, b)):
        ind[s:e + 1, i] = 1.0
    return ind


def average_uniqueness(ind: np.ndarray) -> np.ndarray:
    """Average uniqueness of each column of an indicator matrix (AFML Snippet 4.4)."""
    c = ind.sum(axis=1, keepdims=True)
    u = np.divide(ind, c, out=np.zeros_like(ind), where=c > 0)
    active = ind.sum(axis=0)
    return np.divide(u.sum(axis=0), active, out=np.zeros(ind.shape[1]), where=active > 0)


def seq_bootstrap_probs(ind: np.ndarray, drawn: list[int]) -> np.ndarray:
    """Probability of drawing each event next, given the events already drawn (AFML Snippet 4.5)."""
    drawn_count = ind[:, drawn].sum(axis=1) if drawn else np.zeros(ind.shape[0])
    c = drawn_count[:, None] + ind
    u = np.divide(ind, c, out=np.zeros_like(ind), where=ind > 0)
    active = ind.sum(axis=0)
    avg_u = np.divide(u.sum(axis=0), active, out=np.zeros(ind.shape[1]), where=active > 0)
    return avg_u / avg_u.sum()


def seq_bootstrap(ind: np.ndarray, n_draws: int | None = None,
                  rng: np.random.Generator | None = None) -> list[int]:
    """Draw events with probability proportional to their uniqueness given previous draws."""
    rng = rng or np.random.default_rng()
    n_draws = n_draws or ind.shape[1]
    drawn: list[int] = []
    for _ in range(n_draws):
        drawn.append(int(rng.choice(ind.shape[1], p=seq_bootstrap_probs(ind, drawn))))
    return drawn
