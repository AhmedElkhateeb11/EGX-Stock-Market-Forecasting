"""Phase B3: meta-labeling with a rule primary and a nested ML primary."""
import numpy as np
import pandas as pd
import pytest

from egxml.features.technical import event_features
from egxml.labeling.barriers import panel_triple_barrier
from egxml.labeling.events import attach_cusum_side, panel_cusum_sides
from egxml.labeling.weights import panel_sample_weights
from egxml.models.meta import meta_labels, rule_candidates, run_ml_meta, run_rule_meta
from egxml.synthetic import random_walk_panel, trending_panel
from egxml.validation.splitters import leakage_report

FEATURES = ["ret_5d", "ret_10d", "ret_20d", "vol_20d", "rsi_14"]


def _data(prices):
    sides = panel_cusum_sides(prices, k=1.5)
    ev = panel_triple_barrier(prices, {t: s.index for t, s in sides.items()}, horizon=10)
    ev = attach_cusum_side(ev, sides)
    X = event_features(prices, ev, include_entropy=False)[FEATURES]
    ok = X.notna().all(axis=1).to_numpy()
    ev, X = ev[ok].reset_index(drop=True), X[ok].reset_index(drop=True)
    return ev, X, lambda e: panel_sample_weights(prices, e)["weight"].to_numpy()


@pytest.fixture(scope="module")
def noise():
    return _data(random_walk_panel(n_tickers=10, n_days=1500, seed=7))


@pytest.fixture(scope="module")
def trend():
    return _data(trending_panel(n_tickers=10, n_days=1500, seed=7))


def test_meta_labels_and_candidates():
    assert meta_labels([0.02, -0.01, 0.0]).tolist() == [1, 0, 0]
    ev = pd.DataFrame({"cusum_side": [1, -1, 1]})
    assert rule_candidates(ev).tolist() == [True, False, True]


def test_rule_meta_on_noise_and_trend(noise, trend):
    kw = dict(model="logreg", n_splits=4, inner_splits=3, n_trials=2)
    r_noise = run_rule_meta(*noise, **kw)
    r_trend = run_rule_meta(*trend, **kw)
    assert (r_noise.candidates["cusum_side"] == 1).all()
    assert r_noise.candidates["meta_prob"].notna().all()
    assert abs(r_noise.report_meta["auc"] - 0.5) < 0.06, r_noise.report_meta
    # on a trending panel an upward run tends to continue: most proposals pay and the meta-model ranks them
    assert r_trend.report_primary["precision"] > 0.55
    assert r_trend.report_meta["auc"] > 0.53, r_trend.report_meta
    assert len(r_trend.trials) == 4 * 2


def test_nested_ml_meta_has_no_leak_on_noise(noise):
    ev, X, wf = noise
    r = run_ml_meta(ev, X, wf, primary="logreg", meta="logreg", n_splits=4, inner_splits=3, n_trials=2)
    assert abs(r.extra["primary_auc"] - 0.5) < 0.05
    assert abs(r.report_meta["auc"] - 0.5) < 0.08, r.report_meta
    for k, s in r.extra["audit"].items():
        rep = leakage_report(ev, s["train"], s["test"], embargo_days=10)
        assert rep["n_overlapping"] == 0 and rep["shared_rows"] == 0
    assert (r.candidates["primary_prob"] > 0.5).all()
