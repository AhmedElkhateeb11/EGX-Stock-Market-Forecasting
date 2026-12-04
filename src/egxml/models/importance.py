"""Feature importance (AFML ch. 8; clustered MDA from Lopez de Prado, 2020, Machine Learning
for Asset Managers, ch. 6).

MDI  mean decrease in impurity of a random forest with max_features=1 (each split
     considers one random feature, so a strong feature cannot hide a weaker one).
     In-sample by nature: it says what the forest used, not what generalises.
MDA  mean decrease in accuracy: for each purged CV fold, the increase in weighted
     log loss on the TEST fold when a feature's values are shuffled. Out of sample.
SFI  single-feature importance: purged CV log loss of a model that sees one feature
     only, compared with always predicting the training base rate. Immune to
     substitution between correlated features, blind to interactions.
Clustered MDA  features are grouped by correlation and each group is shuffled as a
     whole, so the 100 correlated alphas cannot mask each other (in plain MDA,
     shuffling one of two near-copies costs nothing because the other is still there).

All scores are "higher = more useful"; for MDA and SFI the unit is log loss (nats).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score

from .cv import weighted_log_loss
from .zoo import fit_model, make_model, predict_proba1


def _summ(rows: list[dict], cols) -> pd.DataFrame:
    d = pd.DataFrame(rows, columns=cols)
    n = len(d)
    out = pd.DataFrame({"mean": d.mean(), "std_err": d.std(ddof=1) / np.sqrt(max(n, 1))})
    out["t"] = out["mean"] / out["std_err"].replace(0, np.nan)
    return out.sort_values("mean", ascending=False)


def mdi(X: pd.DataFrame, y, w=None, n_estimators: int = 400, min_samples_leaf: int = 50,
        seed: int = 42) -> pd.DataFrame:
    Xi = SimpleImputer(strategy="median").fit_transform(X)
    rf = RandomForestClassifier(n_estimators=n_estimators, max_features=1, min_samples_leaf=min_samples_leaf,
                                n_jobs=-1, random_state=seed).fit(Xi, np.asarray(y), sample_weight=w)
    imp = np.array([t.feature_importances_ for t in rf.estimators_])
    tot = imp.sum(axis=1)
    imp = imp[tot > 0] / tot[tot > 0, None]          # trees that made no split carry no information
    out = pd.DataFrame({"mean": imp.mean(axis=0), "std_err": imp.std(axis=0, ddof=1) / np.sqrt(len(imp))},
                       index=X.columns)
    out["t"] = out["mean"] / out["std_err"]
    return out.sort_values("mean", ascending=False)


def mda(model: str, X: pd.DataFrame, y, w, events: pd.DataFrame, splitter, params: dict | None = None,
        groups: dict[str, list[str]] | None = None, seed: int = 42) -> pd.DataFrame:
    """Out-of-sample permutation importance; groups={name: [columns]} shuffles each group as a whole."""
    y, w = np.asarray(y, int), np.ones(len(X)) if w is None else np.asarray(w, float)
    groups = groups or {c: [c] for c in X.columns}
    rng = np.random.default_rng(seed)
    rows = []
    for tr, te in splitter.split(events):
        m = fit_model(make_model(model, params, seed), X.iloc[tr], y[tr], w[tr])
        Xte = X.iloc[te]
        base = weighted_log_loss(y[te], predict_proba1(m, Xte), w[te])
        row = {}
        for g, cols in groups.items():
            Xp = Xte.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].to_numpy()[perm]
            row[g] = weighted_log_loss(y[te], predict_proba1(m, Xp), w[te]) - base
        rows.append(row)
    return _summ(rows, list(groups))


def sfi(model: str, X: pd.DataFrame, y, w, events: pd.DataFrame, splitter, params: dict | None = None,
        seed: int = 42) -> pd.DataFrame:
    """Log-loss improvement over the base rate of a model trained on one feature at a time."""
    y, w = np.asarray(y, int), np.ones(len(X)) if w is None else np.asarray(w, float)
    folds = list(splitter.split(events))
    rows = []
    for tr, te in folds:
        base_p = np.full(len(te), np.average(y[tr], weights=w[tr]))
        base = weighted_log_loss(y[te], base_p, w[te])
        row = {}
        for c in X.columns:
            m = fit_model(make_model(model, params, seed), X.iloc[tr][[c]], y[tr], w[tr])
            row[c] = base - weighted_log_loss(y[te], predict_proba1(m, X.iloc[te][[c]]), w[te])
        rows.append(row)
    return _summ(rows, list(X.columns))


def feature_clusters(X: pd.DataFrame, max_clusters: int = 40, min_clusters: int = 2) -> dict[str, list[str]]:
    """Group features by |Spearman correlation| (average linkage); the number of groups maximises
    the mean silhouette (a simplified version of the ONC algorithm)."""
    corr = X.corr(method="spearman").abs().fillna(0.0).to_numpy(copy=True)
    np.fill_diagonal(corr, 1.0)
    dist = np.clip(1.0 - corr, 0.0, None)
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="average")
    best, best_lab = -np.inf, None
    for k in range(min_clusters, min(max_clusters, len(X.columns) - 1) + 1):
        lab = fcluster(Z, k, criterion="maxclust")
        if len(np.unique(lab)) < 2:
            continue
        s = silhouette_score(dist, lab, metric="precomputed")
        if s > best:
            best, best_lab = s, lab
    groups: dict[str, list[str]] = {}
    for c, l in zip(X.columns, best_lab):
        groups.setdefault(f"C{l:02d}", []).append(c)
    return groups


def importance_table(mdi_df: pd.DataFrame | None, mda_df: pd.DataFrame | None,
                     sfi_df: pd.DataFrame | None) -> pd.DataFrame:
    """One row per feature with each method's score and rank, and the average rank."""
    parts = []
    for name, df in (("MDI", mdi_df), ("MDA", mda_df), ("SFI", sfi_df)):
        if df is not None:
            parts.append(df[["mean", "t"]].rename(columns={"mean": name, "t": f"{name}_t"}))
            parts.append(df["mean"].rank(ascending=False).rename(f"{name}_rank"))
    out = pd.concat(parts, axis=1)
    out["mean_rank"] = out[[c for c in out.columns if c.endswith("_rank")]].mean(axis=1)
    return out.sort_values("mean_rank")
