"""End-to-end leakage canaries on synthetic panels.

random walk -> a correct pipeline finds nothing (AUC ~ 0.5)
trending    -> a correct pipeline finds the planted signal (AUC clearly > 0.5)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from egxml.features.technical import event_features
from egxml.labeling.barriers import panel_triple_barrier
from egxml.labeling.events import panel_cusum_events
from egxml.labeling.weights import panel_sample_weights
from egxml.synthetic import random_walk_panel, trending_panel
from egxml.validation.splitters import PanelPurgedKFold

FEATURES = ["ret_5d", "ret_10d", "ret_20d", "vol_20d", "rsi_14"]


def _oos_auc(prices):
    ev = panel_triple_barrier(prices, panel_cusum_events(prices, k=1.5), horizon=10, vol_span=50)
    X = event_features(prices, ev, include_entropy=False)[FEATURES]
    w = panel_sample_weights(prices, ev)["weight"]
    ok = X.notna().all(axis=1).to_numpy()
    ev, X, w = ev[ok].reset_index(drop=True), X[ok].reset_index(drop=True), w[ok].reset_index(drop=True)
    y = (ev["bin"] > 0).astype(int)
    pred = pd.Series(np.nan, index=ev.index)
    for train, test in PanelPurgedKFold(n_splits=5, embargo_days=10).split(ev):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        m.fit(X.iloc[train], y.iloc[train], logisticregression__sample_weight=w.iloc[train])
        pred.iloc[test] = m.predict_proba(X.iloc[test])[:, 1]
    return roc_auc_score(y, pred), len(ev)


def test_random_walk_has_no_edge():
    auc, n = _oos_auc(random_walk_panel(n_tickers=15, n_days=2000, seed=11))
    assert n > 1000
    assert abs(auc - 0.5) < 0.04, f"AUC {auc:.3f} on pure noise: something leaks"


def test_planted_trend_is_found():
    auc, n = _oos_auc(trending_panel(n_tickers=15, n_days=2000, seed=11))
    assert n > 1000
    assert auc > 0.56, f"AUC {auc:.3f}: the pipeline misses a planted signal"
