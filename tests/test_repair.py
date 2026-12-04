import numpy as np
import pandas as pd
import pytest

from egxml.data.repair import repair_panel, repair_series


def _frame(close, volume=None):
    idx = pd.bdate_range("2020-01-01", periods=len(close))
    close = np.asarray(close, dtype=float)
    vol = np.full(len(close), 1000.0) if volume is None else np.asarray(volume, dtype=float)
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": vol}, index=idx)


def test_unadjusted_split_is_back_adjusted():
    df = _frame([100, 101, 102, 10.3, 10.4, 10.5])          # 1:10 split on day 3
    out, log = repair_series(df)
    assert list(log["kind"]) == ["level_shift"]
    r = out["close"].pct_change().dropna()
    assert r.abs().max() < 0.02                              # the jump is gone
    assert out["close"].iloc[-1] == pytest.approx(10.5)      # latest prices untouched
    assert out["volume"].iloc[0] == pytest.approx(1000 / (10.3 / 102))  # share count consistent


def test_bad_print_spike_is_removed():
    df = _frame([50, 50.5, 5.0, 51, 51.5])                   # one bad print
    out, log = repair_series(df)
    assert list(log["kind"]) == ["spike"]
    assert out["close"].iloc[2] == pytest.approx(50.5)       # filled with the previous close
    assert out["close"].iloc[0] == pytest.approx(50)         # history not rescaled


def test_genuine_limit_moves_are_kept():
    df = _frame([100, 120, 144, 115.2, 92.16])               # +20%, +20%, -20%, -20%: legal on EGX
    out, log = repair_series(df)
    assert log.empty
    pd.testing.assert_frame_equal(out[["close"]], df[["close"]])


def test_two_splits_and_bars_stay_consistent():
    df = _frame([400, 404, 40.5, 41, 4.1, 4.15])
    out, log = repair_series(df)
    assert (log["kind"] == "level_shift").sum() == 2
    assert (out["high"] >= out[["open", "close"]].max(axis=1)).all()
    assert (out["low"] <= out[["open", "close"]].min(axis=1)).all()


def test_panel_log_has_tickers():
    p = {"A": _frame([10, 10.1, 1.0, 10.2]), "B": _frame([5, 5.05, 5.1, 5.2])}
    out, log = repair_panel(p)
    assert set(out) == {"A", "B"} and list(log["ticker"]) == ["A"]
