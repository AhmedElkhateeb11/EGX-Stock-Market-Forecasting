import numpy as np
import pandas as pd
import pytest

from egxml.data.loaders import clean_ohlcv, symbol_from_filename
from egxml.data.universe import screen_universe
from egxml.features.fracdiff import frac_diff_ffd
from egxml.features.technical import lempel_ziv_complexity, ticker_features
from egxml.synthetic import random_walk_panel


def test_fracdiff_d0_is_identity_and_d1_is_first_difference():
    s = pd.Series(np.cumsum(np.random.default_rng(0).normal(size=300)) + 50,
                  index=pd.bdate_range("2020-01-01", periods=300))
    pd.testing.assert_series_equal(frac_diff_ffd(s, 0.0), s, check_names=False)
    pd.testing.assert_series_equal(frac_diff_ffd(s, 1.0), s.diff().dropna(), check_names=False)


def test_lempel_ziv_reference_values():
    assert lempel_ziv_complexity("0010") == 3
    assert lempel_ziv_complexity([0] * 32) == 2


def test_features_are_causal():
    df = random_walk_panel(n_tickers=1, n_days=400, seed=5)["S00"]
    f1 = ticker_features(df)
    shocked = df.copy()
    shocked.iloc[300:] *= 2.0
    f2 = ticker_features(shocked)
    pd.testing.assert_frame_equal(f1.iloc[:300], f2.iloc[:300])


def test_clean_ohlcv_adjusts_and_normalises():
    raw = pd.DataFrame({"Date": ["2024-01-02", "2024-01-01", "2024-01-02"],
                        "Open": [10, 9, 10], "High": [11, 10, 11], "Low": [9, 8, 9],
                        "Close": [10, 9, 10], "Adj Close": [5, 4.5, 5], "Volume": [1, 2, 1]})
    df = clean_ohlcv(raw)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.is_monotonic_increasing and not df.index.duplicated().any()
    assert df["close"].tolist() == [4.5, 5.0]


def test_symbol_from_filename():
    from pathlib import Path
    assert symbol_from_filename(Path("EGX_COMI.parquet")) == ("EGX", "COMI")
    assert symbol_from_filename(Path("FX_IDC_USDEGP.parquet")) == ("FX_IDC", "USDEGP")


def test_screen_flags_jumps_and_illiquidity():
    p = random_walk_panel(n_tickers=3, n_days=900, seed=2)
    p["S01"] = p["S01"].assign(volume=0.0)
    p["S02"].iloc[500:, :4] *= 2.0  # unadjusted 2:1 "split"
    rep, keep = screen_universe(p, min_median_value_egp=1e3)
    assert keep == ["S00"]
    assert "illiquid" in rep.set_index("ticker").loc["S01", "dropped_because"]
    assert "suspicious jump" in rep.set_index("ticker").loc["S02", "dropped_because"]


def test_align_to_calendar_fills_no_trade_days_causally():
    from egxml.data.calendar import align_to_calendar
    cal = pd.bdate_range("2021-01-04", periods=20)
    keep = [d for k, d in enumerate(cal) if k not in (3, 4) and not 8 <= k <= 15]   # gaps of 2 and 8 days
    df = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": np.arange(20.0) + 10, "volume": 7.0},
                      index=cal)[lambda x: x.index.isin(keep)]
    out, summary = align_to_calendar({"X": df}, cal, max_fill=5)
    a = out["X"]
    assert len(a) == 20
    assert (a.loc[cal[3:5], ["open", "high", "low", "close"]] == 12.0).all().all()   # previous close
    assert (a.loc[cal[3:5], "volume"] == 0).all() and a.loc[cal[3:5], "filled"].all()
    assert (a.loc[cal[8:13], "close"] == 17.0).all()        # first 5 days of the long gap filled...
    assert a.loc[cal[13:16], "close"].isna().all()          # ...the rest stays missing
    assert summary.loc[0, "filled"] == 7 and summary.loc[0, "still_missing"] == 3
    # causal: what is filled before day k never depends on bars after k
    out2, _ = align_to_calendar({"X": df.loc[:cal[17]]}, cal, max_fill=5)
    pd.testing.assert_frame_equal(out2["X"], a.loc[:cal[17]])


def test_point_in_time_eligibility_is_causal_and_in_usd():
    from egxml.data.universe import point_in_time_eligibility
    cal = pd.bdate_range("2015-01-01", periods=400)
    rng = np.random.default_rng(0)
    px = {t: pd.DataFrame({"close": 10.0, "volume": v}, index=cal)
          for t, v in [("LIQ", 10_000.0), ("THIN", 1_000.0)]}
    px["THIN"].loc[cal[::3], "volume"] = 0.0                       # a third of days without trades
    fx = pd.Series(np.where(np.arange(400) < 300, 2.0, 4.0), index=cal)   # devaluation on day 300
    el = point_in_time_eligibility(px, fx, min_value_usd=30_000, lookback=100, min_history=150, min_periods=80)
    assert not el["THIN"].any()                                    # value too low and too many zero days
    assert not el["LIQ"].iloc[:149].any() and el["LIQ"].iloc[149:300].all()   # history rule, then EGP 100k = USD 50k
    assert not el["LIQ"].iloc[300:].any()                          # after devaluation USD 25k < 30k
    el2 = point_in_time_eligibility({t: d.iloc[:250] for t, d in px.items()}, fx.iloc[:250],
                                    min_value_usd=30_000, lookback=100, min_history=150, min_periods=80)
    pd.testing.assert_frame_equal(el2, el.iloc[:250])
    del rng
