"""Phase B2: nested-tuned, calibrated out-of-sample predictions."""
import numpy as np
import pandas as pd
import pytest

from egxml.features.technical import event_features
from egxml.labeling.barriers import panel_triple_barrier
from egxml.labeling.events import panel_cusum_events
from egxml.labeling.weights import panel_sample_weights
from egxml.models.cv import Calibrator, oos_predict, weighted_log_loss
from egxml.models.evaluate import classification_report, coverage_curve, reliability_table
from egxml.models.zoo import sample_params
from egxml.synthetic import random_walk_panel, trending_panel
from egxml.validation.splitters import PanelPurgedKFold, leakage_report

FEATURES = ["ret_5d", "ret_10d", "ret_20d", "vol_20d", "rsi_14"]


def _data(prices):
    ev = panel_triple_barrier(prices, panel_cusum_events(prices, k=1.5), horizon=10, vol_span=50)
    X = event_features(prices, ev, include_entropy=False)[FEATURES]
    w = panel_sample_weights(prices, ev)["weight"]
    ok = X.notna().all(axis=1).to_numpy()
    ev, X, w = ev[ok].reset_index(drop=True), X[ok].reset_index(drop=True), w[ok].reset_index(drop=True)
    return ev, X, (ev["bin"] > 0).astype(int).to_numpy(), w.to_numpy()


@pytest.fixture(scope="module")
def noise():
    return _data(random_walk_panel(n_tickers=10, n_days=1500, seed=5))


@pytest.fixture(scope="module")
def trend():
    return _data(trending_panel(n_tickers=10, n_days=1500, seed=5))


def _run(data, name="logreg", n_trials=3):
    ev, X, y, w = data
    return oos_predict(name, X, y, w, ev, PanelPurgedKFold(n_splits=4, embargo_days=10),
                       inner_splits=3, n_trials=n_trials)


def test_every_event_gets_one_prediction_and_trials_are_counted(noise):
    ev, X, y, w = noise
    res = _run(noise)
    assert res.prob.notna().all() and res.fold.between(0, 3).all()
    assert res.n_trials == 4 * 3 and res.trials.groupby("fold")["chosen"].sum().eq(1).all()
    for k, tr in res.train_sets.items():
        te = np.flatnonzero(res.fold.to_numpy() == k)
        rep = leakage_report(ev, tr, te, embargo_days=10)
        assert rep["n_overlapping"] == 0 and rep["shared_rows"] == 0


def test_noise_has_no_edge_and_trend_is_found(noise, trend):
    r_noise = classification_report(noise[2], _run(noise).prob, noise[3])
    r_trend = classification_report(trend[2], _run(trend, "lgbm", 2).prob, trend[3])
    assert abs(r_noise["auc"] - 0.5) < 0.05, r_noise
    assert r_trend["auc"] > 0.56, r_trend
    assert r_trend["log_loss"] < r_trend["log_loss_base"]


def test_calibrated_probabilities_match_frequencies(trend):
    res = _run(trend, "lgbm", 2)
    y = trend[2]
    assert abs(res.prob.mean() - y.mean()) < 0.03
    rel = reliability_table(y, res.prob, n_bins=5)
    assert (rel["mean_pred"] - rel["observed"]).abs().max() < 0.08


def test_calibrator_and_helpers():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.2, 0.8, 4000)
    y = (rng.uniform(size=4000) < true_p).astype(int)
    raw = true_p ** 3                                   # badly calibrated but monotone
    for m in ("isotonic", "sigmoid"):
        c = Calibrator(m).fit(raw, y).predict(raw)
        assert weighted_log_loss(y, c) < weighted_log_loss(y, raw)
    cc = coverage_curve(y, true_p, ret=y - 0.5, n_points=5)
    assert cc["precision"].is_monotonic_increasing and cc["coverage"].iloc[0] == 1.0
    ps = sample_params("lgbm", 8, np.random.default_rng(1))
    assert len({tuple(sorted(p.items())) for p in ps}) == 8


def test_within_fold_auc_removes_pooling_bias():
    from egxml.models.evaluate import within_fold_auc
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    folds = np.repeat(np.arange(5), 400)
    rates = np.array([0.3, 0.7, 0.4, 0.6, 0.5])
    y = (rng.uniform(size=2000) < rates[folds]).astype(int)
    # a pure-noise model predicting each fold's TRAINING base rate (leave-fold-out mean) plus noise
    train_rate = np.array([y[folds != k].mean() for k in range(5)])
    p = train_rate[folds] + rng.normal(0, 0.001, 2000)
    assert roc_auc_score(y, p) < 0.4                       # pooled: strongly below 0.5
    assert abs(within_fold_auc(y, p, folds)["auc_within_fold"] - 0.5) < 0.05
