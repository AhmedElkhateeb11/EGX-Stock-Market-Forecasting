import numpy as np
import pandas as pd
import pytest

from egxml.alphas import operators as op


def _p(rows, cols=("A", "B", "C")):
    return pd.DataFrame(rows, index=pd.bdate_range("2024-01-01", periods=len(rows)), columns=list(cols), dtype=float)


X = _p([[1, 4, 2], [3, 1, 2], [2, 2, 5], [5, 3, 1], [4, 6, 3]])


def test_rank_is_cross_sectional_percentile_with_ties_averaged():
    r = op.rank(_p([[10, 30, 20], [1, 1, 2]]))
    assert r.iloc[0].tolist() == pytest.approx([1 / 3, 1.0, 2 / 3])
    assert r.iloc[1].tolist() == pytest.approx([0.5, 0.5, 1.0])     # tied pair shares average rank 1.5/3


def test_rank_ignores_missing_tickers_that_day():
    r = op.rank(_p([[10, np.nan, 20]]))
    assert r.iloc[0, 0] == pytest.approx(0.5) and np.isnan(r.iloc[0, 1]) and r.iloc[0, 2] == pytest.approx(1.0)


def test_delay_delta():
    assert op.delay(X, 2)["A"].tolist()[2:] == [1, 3, 2]
    assert op.delta(X, 1)["A"].tolist()[1:] == [2, -1, 3, -1]


def test_ts_sum_min_max_std_product():
    assert op.ts_sum(X, 3)["A"].tolist()[2:] == [6, 10, 11]
    assert op.ts_min(X, 3)["B"].tolist()[2:] == [1, 1, 2]
    assert op.ts_max(X, 3)["C"].tolist()[2:] == [5, 5, 5]
    assert op.ts_product(X, 2)["A"].tolist()[1:] == [3, 6, 10, 20]
    assert op.stddev(X, 3)["A"].iloc[2] == pytest.approx(np.std([1, 3, 2], ddof=1))


def test_non_integer_window_is_floored():
    pd.testing.assert_frame_equal(op.ts_sum(X, 3.7), op.ts_sum(X, 3))


def test_ts_argmax_argmin_position_from_oldest():
    # A over the last 3 days at row 4: [2, 5, 4] -> max at position 2, min at position 1
    assert op.ts_argmax(X, 3)["A"].iloc[4] == 2
    assert op.ts_argmin(X, 3)["A"].iloc[4] == 1
    tie = _p([[1, 0, 0], [1, 0, 0], [1, 0, 0]])
    assert op.ts_argmax(tie, 3)["A"].iloc[2] == 3       # ties -> most recent occurrence


def test_ts_rank_of_today_within_window():
    # A at row 3, window [3, 2, 5]: 5 is the largest of 3 -> 1.0 ; row 4 window [2, 5, 4]: 4 is 2nd of 3 -> 2/3
    assert op.ts_rank(X, 3)["A"].iloc[3] == pytest.approx(1.0)
    assert op.ts_rank(X, 3)["A"].iloc[4] == pytest.approx(2 / 3)
    assert op.ts_rank(_p([[2, 0, 0], [2, 0, 0]]), 2)["A"].iloc[1] == pytest.approx(0.75)   # tie -> average rank 1.5/2


def test_decay_linear_weights_today_most():
    # row 2, A = [1, 3, 2] with weights 1,2,3 / 6
    assert op.decay_linear(X, 3)["A"].iloc[2] == pytest.approx((1 * 1 + 3 * 2 + 2 * 3) / 6)


def test_correlation_covariance_match_numpy():
    a, b = X["A"].iloc[:4].to_numpy(), X["B"].iloc[:4].to_numpy()
    y = X[["B", "A", "C"]].set_axis(["A", "B", "C"], axis=1)
    assert op.correlation(X, y, 4)["A"].iloc[3] == pytest.approx(np.corrcoef(a, b)[0, 1])
    assert op.covariance(X, y, 4)["A"].iloc[3] == pytest.approx(np.cov(a, b, ddof=1)[0, 1])


def test_correlation_of_constant_window_is_nan_not_inf():
    c = op.correlation(_p([[1, 1, 1]] * 5), X, 3)
    assert not np.isinf(c.to_numpy()).any()


def test_scale_sums_abs_to_a():
    s = op.scale(_p([[1, -3, 0], [2, 2, 4]]), 2.0)
    assert s.abs().sum(axis=1).tolist() == pytest.approx([2.0, 2.0])


def test_indneutralize_demeans_within_groups():
    x = _p([[1, 3, 10], [2, 2, 7]])
    out = op.indneutralize(x, pd.Series({"A": "g1", "B": "g1", "C": "g2"}))
    assert out.iloc[0].tolist() == pytest.approx([-1, 1, 0])
    assert out.iloc[1].tolist() == pytest.approx([0, 0, 0])


def test_signedpower_and_where_and_compare_keep_nan():
    assert op.signedpower(_p([[-2, 3, 0]]), 2).iloc[0].tolist() == [-4, 9, 0]
    x = _p([[1, np.nan, 3]])
    c = op.compare("<", x, 2)
    assert c.iloc[0, 0] == True and pd.isna(c.iloc[0, 1]) and c.iloc[0, 2] == False  # noqa: E712
    w = op.where(c, 10, -10)
    assert w.iloc[0, 0] == 10 and np.isnan(w.iloc[0, 1]) and w.iloc[0, 2] == -10
    assert op.as_float(c).iloc[0, 0] == 1.0 and np.isnan(op.as_float(c).iloc[0, 1])


def test_min_max_integer_is_time_series_panel_is_elementwise():
    pd.testing.assert_frame_equal(op.max_(X, 3), op.ts_max(X, 3))
    y = X * 0 + 3
    assert op.min_(X, y)["A"].tolist() == [1, 3, 2, 3, 3]


def test_windows_with_missing_data_are_nan():
    x = X.copy()
    x.iloc[2, 0] = np.nan
    for f in (op.ts_rank, op.decay_linear, op.ts_argmax, op.ts_sum, op.ts_max):
        v = f(x, 3)["A"]
        assert v.iloc[2:5].isna().all(), f.__name__


@pytest.mark.parametrize("f", [op.ts_rank, op.decay_linear, op.ts_argmax, op.ts_argmin, op.ts_sum,
                               op.ts_product, op.stddev, op.ts_min, op.ts_max, op.delta, op.delay])
def test_time_series_operators_are_causal(f):
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(60, 4)), index=pd.bdate_range("2024-01-01", periods=60))
    y = x.copy()
    y.iloc[40:] = rng.normal(size=(20, 4)) * 100
    pd.testing.assert_frame_equal(f(x, 5).iloc[:40], f(y, 5).iloc[:40])


# --------------------------------------------------------------------------- inputs
from egxml.alphas.inputs import build_groups, build_inputs  # noqa: E402


def test_build_inputs_shapes_returns_and_adv():
    idx = pd.bdate_range("2024-01-01", periods=4)
    a = pd.DataFrame({"open": [10, 11, 12, 13], "high": [11, 12, 13, 14], "low": [9, 10, 11, 12],
                      "close": [10, 11, 12, 13], "volume": [100, 100, 200, 200]}, index=idx, dtype=float)
    b = a.drop(idx[1]) * 2      # B misses one day
    inp = build_inputs({"A": a, "B": b})
    assert inp.close.shape == (4, 2)
    assert np.isnan(inp.returns.loc[idx[2], "B"])               # no return across B's missing day
    assert inp.returns.loc[idx[1], "A"] == pytest.approx(0.1)
    assert inp.vwap.loc[idx[0], "A"] == pytest.approx(10)
    assert inp.adv(2).loc[idx[1], "A"] == pytest.approx((10 * 100 + 11 * 100) / 2)


def test_groups_fall_back_from_small_industries():
    snap = pd.DataFrame({"name": list("ABCDEFG"),
                         "sector": ["Fin"] * 4 + ["Ind"] * 2 + ["Tech"],
                         "industry": ["Banks"] * 3 + ["Insurance"] + ["Steel"] * 2 + ["Software"]})
    g = build_groups(list("ABCDEFG"), snap, min_group_size=3)
    assert g["industry"]["A"] == "Banks"
    assert g["industry"]["D"] == "sector:Fin"        # 1 insurer -> its sector
    assert g["sector"]["E"] == "Other" and g["sector"]["G"] == "Other"   # sectors with < 3 stocks
    assert g["industry"]["E"] == "sector:Other"


def test_build_groups_do_not_depend_on_which_tickers_have_data():
    from egxml.alphas.inputs import build_groups
    snap = pd.DataFrame({"name": list("ABCDEFG"), "sector": ["S1"] * 4 + ["S2"] * 3,
                         "industry": ["i1", "i1", "i1", "i2", "j1", "j1", "j2"]})
    full = build_groups(list("ABCDEFG"), snap)
    part = build_groups(list("ABDE"), snap)                 # C, F, G not listed yet
    for k in ("sector", "industry"):
        pd.testing.assert_series_equal(part[k], full[k].loc[list("ABDE")])
    assert full["industry"]["A"] == "i1" and full["industry"]["D"] == "sector:S1"


def test_ties_survive_floating_point_noise():
    idx = pd.bdate_range("2020-01-01", periods=6)
    a = pd.DataFrame({"A": [0.1 + 0.2, 0.3, 0.3, 0.3, 0.3, 0.3], "B": [1.0] * 6}, index=idx)   # 0.1 + 0.2 != 0.3
    assert op.ts_rank(a, 6)["A"].iloc[-1] == (0 + (6 + 1) / 2) / 6
    assert op.ts_argmax(a, 6)["A"].iloc[-1] == 6
    assert op.rank(pd.DataFrame({"A": [0.1 + 0.2], "B": [0.3]}))["A"].iloc[0] == 0.75
    assert op.compare("<", a[["A"]], 0.3)["A"].iloc[0] is False or op.compare("<", a[["A"]], 0.3)["A"].iloc[0] == 0
    assert np.isnan(op.snap(np.array([np.nan]))[0]) and op.snap(np.array([0.0]))[0] == 0.0
