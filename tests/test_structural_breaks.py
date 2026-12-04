import warnings

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import adfuller

from egxml.features.structural_breaks import adf_tstat, bsadf


def _series(y):
    return pd.Series(y, index=pd.bdate_range("2015-01-01", periods=len(y)))


def test_adf_tstat_matches_statsmodels():
    y = np.cumsum(np.random.default_rng(0).normal(size=400))
    ours = adf_tstat(y, lags=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = adfuller(y, maxlag=1, regression="c", autolag=None)[0]
    assert ours == pytest.approx(ref, rel=1e-6)


def test_bsadf_high_on_explosive_low_on_random_walk():
    rng = np.random.default_rng(1)
    rw = np.cumsum(rng.normal(0, 0.01, 500))
    bubble = rw.copy()
    for t in range(400, 500):                      # explosive run at the end
        bubble[t] = bubble[t - 1] * 1.0 + 0.03 * (bubble[t - 1] - bubble[399]) + 0.004 + rng.normal(0, 0.002)
    b_rw = bsadf(_series(rw), min_window=50, max_window=200, step=10).iloc[-1]
    b_bub = bsadf(_series(bubble), min_window=50, max_window=200, step=10).iloc[-1]
    assert b_bub > 3 > b_rw


def test_bsadf_is_causal_and_supports_event_dates():
    y = np.cumsum(np.random.default_rng(2).normal(0, 0.01, 300))
    s = _series(y)
    shocked = s.copy()
    shocked.iloc[200:] += 5
    a = bsadf(s, min_window=40, max_window=120, step=10)
    b = bsadf(shocked, min_window=40, max_window=120, step=10)
    pd.testing.assert_series_equal(a.iloc[:200], b.iloc[:200])
    d = s.index[[150, 250]]
    pd.testing.assert_series_equal(bsadf(s, dates=d, min_window=40, max_window=120, step=10), a.loc[d], check_names=False)
