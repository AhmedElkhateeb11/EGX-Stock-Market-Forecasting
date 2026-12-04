"""Classification metrics for out-of-sample probabilities, weighted and unweighted."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .cv import weighted_log_loss


def classification_report(y, p, w=None, threshold: float = 0.5) -> dict:
    y, p = np.asarray(y, int), np.asarray(p, float)
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    w = np.ones_like(p) if w is None else np.asarray(w, float)[ok]
    base = float(np.average(y, weights=w))
    take = p > threshold
    return {
        "n": int(len(y)),
        "base_rate": base,
        "log_loss": weighted_log_loss(y, p, w),
        "log_loss_base": weighted_log_loss(y, np.full_like(p, base), w),
        "brier": float(np.average((p - y) ** 2, weights=w)),
        "brier_base": float(np.average((base - y) ** 2, weights=w)),
        "auc": float(roc_auc_score(y, p, sample_weight=w)) if len(np.unique(y)) == 2 else np.nan,
        "accuracy": float(np.average((p > threshold) == y, weights=w)),
        "coverage": float(take.mean()),
        "precision": float(np.average(y[take], weights=w[take])) if take.any() else np.nan,
        "recall": float(np.sum(w * take * y) / np.sum(w * y)) if np.sum(w * y) > 0 else np.nan,
    }


def coverage_curve(y, p, ret=None, n_points: int = 20) -> pd.DataFrame:
    """Keep only the trades with the highest probabilities: how good are the kept ones?

    One row per coverage level (share of candidates kept, from 100% down): the
    probability cut-off, precision (share of kept trades that made money) and,
    if ret is given, the mean return of the kept trades.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    r = None if ret is None else np.asarray(ret, float)[ok]
    order = np.argsort(-p, kind="stable")
    rows = []
    for c in np.linspace(1.0, 1.0 / n_points, n_points):
        k = max(1, int(round(c * len(p))))
        sel = order[:k]
        rows.append({"coverage": k / len(p), "cutoff": float(p[sel].min()), "precision": float(y[sel].mean()),
                     **({"mean_ret": float(r[sel].mean())} if r is not None else {})})
    return pd.DataFrame(rows)


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted vs observed frequency in equal-count bins of the prediction."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = ~np.isnan(p)
    d = pd.DataFrame({"y": y[ok], "p": p[ok]})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=False)
    return d.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean")).reset_index()


def within_fold_auc(y, p, fold) -> dict:
    """AUC computed inside each CV fold, then averaged.

    Pooling out-of-sample predictions across folds mixes models fitted on different
    training sets. On pure noise this pooled AUC is biased BELOW 0.5: each fold's
    predictions centre on its training base rate, which is high exactly when the test
    fold's own base rate is low (the test fold is left out of the training mean).
    The within-fold AUC has no such bias; report both.
    """
    y, p, f = np.asarray(y, int), np.asarray(p, float), np.asarray(fold)
    out = {}
    for k in np.unique(f[f >= 0]):
        m = (f == k) & ~np.isnan(p)
        if len(np.unique(y[m])) == 2:
            out[int(k)] = float(roc_auc_score(y[m], p[m]))
    vals = list(out.values())
    return {"auc_within_fold": float(np.mean(vals)) if vals else np.nan, "auc_by_fold": out}
