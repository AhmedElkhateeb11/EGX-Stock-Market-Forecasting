"""Model factory and search spaces.

Every model takes sample weights and missing values:
- logreg: median imputation (fitted on the training fold) + standardisation + L2 logistic regression
- rf:     median imputation + random forest (balanced bootstrap off; weights carry the AFML uniqueness)
- lgbm:   LightGBM, which handles missing values natively
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULTS: dict[str, dict[str, Any]] = {
    "logreg": {"C": 0.05},
    "rf": {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 50, "max_features": 0.3},
    "lgbm": {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 300,
             "colsample_bytree": 0.5, "subsample": 0.7, "reg_lambda": 5.0},
}

SEARCH_SPACES: dict[str, dict[str, list]] = {
    "logreg": {"C": [0.002, 0.01, 0.05, 0.2, 1.0]},
    "rf": {"max_depth": [4, 6, 8], "min_samples_leaf": [20, 50, 150], "max_features": [0.1, 0.3, 0.5]},
    "lgbm": {"n_estimators": [150, 300, 500], "learning_rate": [0.02, 0.05], "num_leaves": [7, 15, 31],
             "min_child_samples": [100, 300, 1000], "colsample_bytree": [0.3, 0.6], "reg_lambda": [0.0, 5.0, 20.0]},
}


def make_model(name: str, params: dict | None = None, seed: int = 42):
    p = {**DEFAULTS[name], **(params or {})}
    if name == "logreg":
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                         ("model", LogisticRegression(C=p["C"], max_iter=3000))])
    if name == "rf":
        return Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("model", RandomForestClassifier(random_state=seed, n_jobs=-1, **p))])
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=seed, n_jobs=2, verbose=-1, subsample_freq=1, **p)
    raise ValueError(f"unknown model {name!r}")


def fit_model(model, X, y, w=None):
    if w is None:
        return model.fit(X, y)
    if isinstance(model, Pipeline):
        return model.fit(X, y, model__sample_weight=np.asarray(w))
    return model.fit(X, y, sample_weight=np.asarray(w))


def predict_proba1(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def sample_params(name: str, n: int, rng: np.random.Generator) -> list[dict]:
    """n distinct random draws from the search space (the default is always the first trial)."""
    space = SEARCH_SPACES[name]
    keys = list(space)
    seen, out = set(), [dict(DEFAULTS[name])]
    seen.add(tuple(sorted(out[0].items())))
    total = int(np.prod([len(v) for v in space.values()]))
    while len(out) < min(n, total + 1):
        cand = {**DEFAULTS[name], **{k: space[k][rng.integers(len(space[k]))] for k in keys}}
        key = tuple(sorted(cand.items()))
        if key not in seen:
            seen.add(key)
            out.append(cand)
    return out[:n]
