"""Phase B1: CUSUM direction, market/regime features and the full event feature matrix."""
import numpy as np
import pandas as pd
import pytest

from egxml.alphas.engine import compute_alphas
from egxml.alphas.formulas import ALPHAS
from egxml.alphas.inputs import build_inputs
from egxml.features.build import build_event_features
from egxml.features.market import asof_before, market_features
from egxml.labeling.barriers import panel_triple_barrier
from egxml.labeling.events import attach_cusum_side, cusum_events, cusum_filter, panel_cusum_sides
from egxml.synthetic import random_walk_panel

CUT = 520


def test_cusum_events_report_direction():
    idx = pd.bdate_range("2020-01-01", periods=40)
    up = pd.Series(np.exp(np.r_[np.zeros(10), np.linspace(0, 0.3, 15), 0.3 - np.linspace(0, 0.3, 15)]), index=idx)
    ev = cusum_events(up, 0.05)
    assert set(ev.unique()) == {1, -1}
    assert (ev.loc[:idx[24]] == 1).all() and (ev.loc[idx[26]:] == -1).all()
    assert cusum_filter(up, 0.05).equals(ev.index)


def test_asof_before_uses_only_earlier_dates():
    fx = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-05"]))
    cal = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-07"])
    out = asof_before(fx, pd.DatetimeIndex(cal))
    assert out.tolist() == [1.0, 1.0, 2.0, 3.0]      # the 3rd is not visible on the 3rd


@pytest.fixture(scope="module")
def panel():
    p = random_walk_panel(n_tickers=24, n_days=700, seed=3)
    idx = p["S00"].index
    index_close = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, len(idx)))), index=idx)
    fx_idx = pd.bdate_range(idx[0] - pd.Timedelta(days=3), idx[-1], freq="B")[::1]
    fx = pd.Series(np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.003, len(fx_idx)))), index=fx_idx)
    return p, index_close, fx


def _matrix(p, index_close, fx):
    sides = panel_cusum_sides(p, k=2.0)
    ev = panel_triple_barrier(p, {t: s.index for t, s in sides.items()}, horizon=10)
    ev = attach_cusum_side(ev, sides)
    closes = pd.DataFrame({t: d["close"] for t, d in p.items()})
    mkt = market_features(index_close, closes, fx, bsadf_step=10)
    alphas, _ = compute_alphas(build_inputs(p), ALPHAS, names=["alpha001", "alpha012", "alpha041", "alpha101"])
    fm = build_event_features(p, ev, market=mkt, alpha_panels=alphas, fracdiff_burn_in=300)
    return ev, fm


def test_feature_matrix_shape_and_families(panel):
    ev, fm = _matrix(*panel)
    assert len(fm.X) == len(ev) and set(fm.X.columns) == set(fm.columns("afml", "regime", "alpha"))
    assert {"fracdiff", "stock_bsadf", "mkt_px_to_sma200", "breadth_sma200", "fx_chg_20d"} <= set(fm.X.columns)
    assert set(ev["cusum_side"].unique()) <= {1, -1}
    late = fm.X[pd.DatetimeIndex(ev["t0"]) > ev["t0"].min() + pd.Timedelta(days=500)]
    assert late.notna().mean().min() > 0.8


def test_feature_matrix_is_causal(panel):
    """Cut every input at day CUT: features of events up to that day must not change."""
    p, index_close, fx = panel
    ev, fm = _matrix(p, index_close, fx)
    cut = p["S00"].index[CUT]
    p2 = {t: d.loc[:cut] for t, d in p.items()}
    ev2, fm2 = _matrix(p2, index_close.loc[:cut], fx.loc[:cut])
    key = ["ticker", "t0"]
    a = ev[key].join(fm.X).set_index(key)
    b = ev2[key].join(fm2.X).set_index(key)
    common = a.index.intersection(b.index)
    assert len(common) > 100
    a, b = a.loc[common, fm.X.columns], b.loc[common, fm.X.columns]
    same = np.isclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True, rtol=1e-9, atol=1e-12)
    bad = a.columns[~same.all(axis=0)].tolist()
    assert not bad, f"features change when the future is removed: {bad}"


def test_mask_extremes():
    from egxml.features.build import mask_extremes
    X = pd.DataFrame({"a": [1.0, np.inf, 2e12, -3e11], "b": [0.0, 1.0, 2.0, 3.0]})
    Y, n = mask_extremes(X)
    assert Y["a"].isna().tolist() == [False, True, True, True] and n.to_dict() == {"a": 2}
