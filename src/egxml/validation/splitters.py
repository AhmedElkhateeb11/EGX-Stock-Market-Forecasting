"""Time-based purged splitters for a panel of events.

Why not the old PurgedKFold (afml-multi-stock-pipeline/src/cross_validation.py)?
- It split by row position. In a panel, rows from many tickers share dates, so a
  position-based split cuts through a single day and mixes train/test in time.
- It purged training events *before* the test fold, but training events *after*
  the fold were only removed by a row-count embargo, so an event starting before
  the test fold's last exit could stay in training.

Here every decision uses dates:
  test window = [first t0 in the test block, last t1 in the test block]
  a training event is kept only if it ends before the window starts (t1 < start)
  or starts after the window ends plus an embargo of N trading days.
Labels of any ticker that overlap the window in time are purged, because EGX
stocks move together and a co-moving stock's label leaks the test period.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd


def _calendar(events: pd.DataFrame, calendar: pd.DatetimeIndex | None) -> pd.DatetimeIndex:
    if calendar is not None:
        return pd.DatetimeIndex(calendar).sort_values().unique()
    return pd.DatetimeIndex(pd.concat([events["t0"], events["t1"]])).sort_values().unique()


def _shift_trading_days(cal: pd.DatetimeIndex, date: pd.Timestamp, n: int) -> pd.Timestamp:
    """The date n trading days after `date` on `cal` (or the last date / +inf when off the end)."""
    pos = cal.searchsorted(date, side="right") - 1 + n
    return cal[pos] if pos < len(cal) else pd.Timestamp.max


def purged_train_mask(events: pd.DataFrame, test_start: pd.Timestamp, test_end: pd.Timestamp,
                      embargo_end: pd.Timestamp) -> np.ndarray:
    """True for events that may train a model tested on [test_start, test_end] (+ embargo)."""
    t0 = pd.DatetimeIndex(events["t0"])
    t1 = pd.DatetimeIndex(events["t1"])
    return np.asarray((t1 < test_start) | (t0 > embargo_end))


@dataclass
class PanelPurgedKFold:
    """K contiguous blocks in time; every event is tested exactly once.

    Blocks are cut on event dates (all tickers of one day stay in the same block)
    so that each block holds roughly the same number of events.
    """
    n_splits: int = 5
    embargo_days: int = 10
    calendar: pd.DatetimeIndex | None = None

    def split(self, events: pd.DataFrame) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        _check_sorted(events)
        cal = _calendar(events, self.calendar)
        dates = pd.DatetimeIndex(events["t0"])
        uniq = dates.unique()
        counts = dates.value_counts().reindex(uniq).to_numpy()
        cum = np.cumsum(counts) / counts.sum()
        block_of_date = np.minimum((cum * self.n_splits - 1e-9).astype(int), self.n_splits - 1)
        block = pd.Series(block_of_date, index=uniq).reindex(dates).to_numpy()
        for k in range(self.n_splits):
            test = np.flatnonzero(block == k)
            if test.size == 0:
                continue
            start = dates[test].min()
            end = pd.DatetimeIndex(events["t1"].iloc[test]).max()
            emb = _shift_trading_days(cal, end, self.embargo_days)
            train = np.flatnonzero(purged_train_mask(events, start, end, emb))
            yield train, test

    def get_n_splits(self) -> int:
        return self.n_splits


@dataclass
class WalkForward:
    """Expanding-window walk-forward: test one calendar year at a time, train only on the past.

    Training events must end before the test year starts (purge); nothing after
    the test year is ever used.
    """
    first_test_year: int
    last_test_year: int | None = None
    min_train_events: int = 200

    def split(self, events: pd.DataFrame) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        _check_sorted(events)
        t0 = pd.DatetimeIndex(events["t0"])
        t1 = pd.DatetimeIndex(events["t1"])
        last = self.last_test_year or int(t0.year.max())
        for year in range(self.first_test_year, last + 1):
            start = pd.Timestamp(f"{year}-01-01")
            test = np.flatnonzero(np.asarray(t0.year == year))
            train = np.flatnonzero(np.asarray(t1 < start))
            if test.size and train.size >= self.min_train_events:
                yield train, test


def split_holdout(events: pd.DataFrame, holdout_start: str | pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    """Development events end before the holdout starts; holdout events start on/after it.

    Events that straddle the boundary belong to neither (dropped), so nothing in
    development has seen holdout prices.
    """
    hs = pd.Timestamp(holdout_start)
    dev = np.flatnonzero(np.asarray(pd.DatetimeIndex(events["t1"]) < hs))
    hold = np.flatnonzero(np.asarray(pd.DatetimeIndex(events["t0"]) >= hs))
    return dev, hold


def leakage_report(events: pd.DataFrame, train: np.ndarray, test: np.ndarray,
                   embargo_days: int = 0, calendar: pd.DatetimeIndex | None = None) -> dict:
    """Count training events that overlap the test window (+ embargo). Must be 0."""
    cal = _calendar(events, calendar)
    start = pd.DatetimeIndex(events["t0"].iloc[test]).min()
    end = pd.DatetimeIndex(events["t1"].iloc[test]).max()
    emb = _shift_trading_days(cal, end, embargo_days)
    ok = purged_train_mask(events.iloc[train], start, end, emb)
    return {"n_train": int(len(train)), "n_test": int(len(test)),
            "n_overlapping": int((~ok).sum()), "shared_rows": int(np.intersect1d(train, test).size)}


def _check_sorted(events: pd.DataFrame) -> None:
    if not pd.DatetimeIndex(events["t0"]).is_monotonic_increasing:
        raise ValueError("events must be sorted by t0 (panel_triple_barrier does this)")


@dataclass
class PanelCombinatorialPurgedCV:
    """Combinatorial purged CV for panels (AFML ch. 12), with the same date-based purging.

    Events are cut into n_groups contiguous time blocks (same-day events stay together).
    Every combination of n_test_groups blocks is a test set: C(N, k) splits. Training
    events must not overlap ANY test block's window [first t0, last t1] or its embargo.
    Each block is tested in C(N-1, k-1) splits, which rebuild that many complete
    out-of-sample paths (`paths`).
    """
    n_groups: int = 6
    n_test_groups: int = 2
    embargo_days: int = 10
    calendar: pd.DatetimeIndex | None = None

    def groups(self, events: pd.DataFrame) -> np.ndarray:
        _check_sorted(events)
        dates = pd.DatetimeIndex(events["t0"])
        uniq = dates.unique()
        counts = dates.value_counts().reindex(uniq).to_numpy()
        cum = np.cumsum(counts) / counts.sum()
        g = np.minimum((cum * self.n_groups - 1e-9).astype(int), self.n_groups - 1)
        return pd.Series(g, index=uniq).reindex(dates).to_numpy()

    def split(self, events: pd.DataFrame) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        from itertools import combinations
        cal = _calendar(events, self.calendar)
        g = self.groups(events)
        t1 = pd.DatetimeIndex(events["t1"])
        dates = pd.DatetimeIndex(events["t0"])
        for combo in combinations(range(self.n_groups), self.n_test_groups):
            test = np.flatnonzero(np.isin(g, combo))
            ok = np.ones(len(events), bool)
            ok[test] = False
            for k in combo:
                blk = np.flatnonzero(g == k)
                start, end = dates[blk].min(), t1[blk].max()
                ok &= purged_train_mask(events, start, end, _shift_trading_days(cal, end, self.embargo_days))
            yield np.flatnonzero(ok), test

    def paths(self, events: pd.DataFrame) -> list[list[tuple[int, int]]]:
        """For each path, the (split index, group) pairs that make up a full out-of-sample history."""
        from itertools import combinations
        combos = list(combinations(range(self.n_groups), self.n_test_groups))
        n_paths = len([c for c in combos if 0 in c])
        used = {k: 0 for k in range(self.n_groups)}
        paths = [[] for _ in range(n_paths)]
        for s, combo in enumerate(combos):
            for k in combo:
                paths[used[k]].append((s, k))
                used[k] += 1
        return paths
