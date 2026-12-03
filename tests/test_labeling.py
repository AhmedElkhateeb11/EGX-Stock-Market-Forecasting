import numpy as np
import pandas as pd
import pytest

from egxml.labeling.barriers import panel_triple_barrier, triple_barrier
from egxml.labeling.events import cusum_filter


def _series(values, start="2024-01-01", freq="B"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq=freq), dtype=float)


# --------------------------------------------------------------------------- CUSUM
def test_cusum_fires_once_per_threshold_crossing():
    # +3% then flat: cumulative log return 0.0296 > 0.02 on day 1, then resets
    close = _series([100, 103, 103, 103, 100.0, 97.0])
    ev = cusum_filter(close, 0.02)
    assert list(ev) == [close.index[1], close.index[4], close.index[5]]


def test_cusum_accumulates_small_moves():
    # five +0.5% moves: fires when the running sum passes 2%, i.e. on the 5th move
    close = _series(100 * np.exp(np.cumsum([0] + [0.005] * 5)))
    assert list(cusum_filter(close, 0.02)) == [close.index[5]]


def test_cusum_threshold_series_nan_blocks_events():
    close = _series([100, 110, 121, 133.1])
    h = pd.Series(np.nan, index=close.index)
    assert len(cusum_filter(close, h)) == 0


# --------------------------------------------------------------------------- triple barrier
def _vol(close, v):
    return pd.Series(v, index=close.index)


def test_profit_take_first():
    close = _series([100, 101, 103, 99, 99, 99])
    out = triple_barrier(close, close.index[[0]], _vol(close, 0.02), horizon=4, scale_by_sqrt_h=False)
    row = out.iloc[0]
    assert row["barrier"] == "pt" and row["t1"] == close.index[2] and row["bin"] == 1


def test_stop_loss_first():
    close = _series([100, 99, 97, 105, 105, 105])
    row = triple_barrier(close, close.index[[0]], _vol(close, 0.02), horizon=4, scale_by_sqrt_h=False).iloc[0]
    assert row["barrier"] == "sl" and row["t1"] == close.index[2] and row["bin"] == -1


def test_vertical_barrier_counts_trading_days_not_calendar_days():
    # irregular calendar (holiday gaps): the vertical barrier must be exactly 3 rows later
    idx = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-08", "2024-01-09", "2024-01-15", "2024-01-16"])
    close = pd.Series([100, 100.5, 100.2, 100.4, 100.1, 100.3], index=idx)
    row = triple_barrier(close, idx[[0]], _vol(close, 0.05), horizon=3, scale_by_sqrt_h=False).iloc[0]
    assert row["barrier"] == "vb" and row["t1"] == idx[3]
    assert row["ret"] == pytest.approx(100.4 / 100 - 1)


def test_events_too_close_to_the_end_are_dropped():
    close = _series([100, 101, 102, 103])
    out = triple_barrier(close, close.index[[1, 2]], _vol(close, 0.5), horizon=2, scale_by_sqrt_h=False)
    assert list(out["t0"]) == [close.index[1]]


def test_sqrt_h_scaling_widens_barriers():
    close = _series([100, 103, 103, 103, 103, 103])
    narrow = triple_barrier(close, close.index[[0]], _vol(close, 0.02), 4, scale_by_sqrt_h=False).iloc[0]
    wide = triple_barrier(close, close.index[[0]], _vol(close, 0.02), 4, scale_by_sqrt_h=True).iloc[0]
    assert narrow["barrier"] == "pt" and wide["barrier"] == "vb"  # 3% < 2% x sqrt(4) = 4%


def test_panel_output_sorted_and_complete():
    a = _series(100 * np.exp(np.cumsum(np.r_[0, np.full(99, 0.01)])))
    b = _series(100 * np.exp(np.cumsum(np.r_[0, np.full(99, -0.01)])))
    prices = {"A": pd.DataFrame({"close": a}), "B": pd.DataFrame({"close": b})}
    events = {"A": a.index[[60, 70]], "B": b.index[[60, 65]]}
    out = panel_triple_barrier(prices, events, horizon=5, vol_span=20)
    assert pd.DatetimeIndex(out["t0"]).is_monotonic_increasing
    assert set(out["ticker"]) == {"A", "B"}
    assert (out.loc[out.ticker == "A", "bin"] == 1).all() and (out.loc[out.ticker == "B", "bin"] == -1).all()
    assert (pd.DatetimeIndex(out["t1"]) > pd.DatetimeIndex(out["t0"])).all()
