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
