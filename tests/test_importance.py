"""Phase B5: feature importance recovers planted features (AFML ch. 8 synthetic test)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from egxml.models.importance import feature_clusters, importance_table, mda, mdi, sfi
from egxml.validation.splitters import PanelPurgedKFold


@pytest.fixture(scope="module")
def planted():
    # 4 informative, 4 redundant (linear mixes of the informative), 12 noise; then add near-copies
    X, y = make_classification(n_samples=3000, n_features=20, n_informative=4, n_redundant=4, n_repeated=0,
                               shuffle=False, flip_y=0.1, class_sep=0.8, random_state=0)
    cols = [f"I{i}" for i in range(4)] + [f"R{i}" for i in range(4)] + [f"N{i}" for i in range(12)]
    rng = np.random.default_rng(0)
    order = rng.permutation(len(y))                         # shuffle=False also sorts rows by class
    X, y = pd.DataFrame(X[order], columns=cols), y[order]
    X["I0_copy"] = X["I0"] + rng.normal(0, 0.05, len(X))       # substitute that masks I0 in plain MDA
    dates = pd.bdate_range("2010-01-01", periods=len(X))
    events = pd.DataFrame({"t0": dates, "t1": dates})
    return X, y, events


def _signal(df, k=8):
    top = df.index[:k]
    return sum(c[0] in "IR" for c in top)


def test_mdi_mda_sfi_rank_planted_features_first(planted):
    X, y, ev = planted
    cv = PanelPurgedKFold(n_splits=4, embargo_days=0)
    params = {"n_estimators": 150, "num_leaves": 7, "min_child_samples": 50}
    m_mdi = mdi(X, y, n_estimators=200, min_samples_leaf=20)
    m_mda = mda("lgbm", X, y, None, ev, cv, params)
    m_sfi = sfi("lgbm", X, y, None, ev, cv, {"n_estimators": 60, "num_leaves": 5, "min_child_samples": 50})
    for df in (m_mdi, m_mda, m_sfi):
        assert _signal(df) >= 6, df.head(10)
    noise = [c for c in X.columns if c.startswith("N")]
    assert m_sfi.loc[noise, "mean"].max() < m_sfi.loc[["I0", "I0_copy"], "mean"].min()
    tab = importance_table(m_mdi, m_mda, m_sfi)
    assert tab.index[0][0] in "IR" and {"MDI_rank", "MDA_rank", "SFI_rank", "mean_rank"} <= set(tab.columns)


def test_clustered_mda_undoes_substitution(planted):
    X, y, ev = planted
    groups = feature_clusters(X)
    g_of = {c: g for g, cs in groups.items() for c in cs}
    assert g_of["I0"] == g_of["I0_copy"]
    assert all(len(groups[g_of[n]]) == 1 or all(c.startswith("N") for c in groups[g_of[n]])
               for n in X.columns if n.startswith("N"))
    cv = PanelPurgedKFold(n_splits=4, embargo_days=0)
    params = {"n_estimators": 150, "num_leaves": 7, "min_child_samples": 50}
    plain = mda("lgbm", X, y, None, ev, cv, params)
    clus = mda("lgbm", X, y, None, ev, cv, params, groups=groups)
    # shuffling I0 alone hardly matters (its copy remains); shuffling the pair does
    pair = clus.loc[g_of["I0"], "mean"]
    assert pair > 2 * max(plain.loc["I0", "mean"], plain.loc["I0_copy", "mean"])
    noise_groups = {g_of[c] for c in X.columns if c.startswith("N")}
    assert clus.loc[list(noise_groups), "mean"].max() < pair


def test_mdi_ignores_trees_without_splits():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    y = (X["a"] > 0).astype(int)
    out = mdi(X, y, n_estimators=50, min_samples_leaf=95)    # large leaves: about half the trees cannot split
    assert out["mean"].notna().all() and np.isclose(out["mean"].sum(), 1.0)
