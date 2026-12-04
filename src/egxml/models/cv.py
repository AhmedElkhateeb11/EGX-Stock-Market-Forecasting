"""Out-of-sample predictions with nested tuning and calibration, all inside purged folds.

oos_predict(...) gives every event exactly one probability from a model that never saw
it, or any event whose label overlaps it:

  for each outer fold (purged, embargoed; validation/splitters.py)
      inner purged k-fold on the outer-TRAINING events only:
          every candidate hyperparameter set -> inner out-of-sample predictions -> weighted log loss
      best set (lowest inner log loss) -> refit on all outer-training events -> raw test probabilities
      calibration map fitted on the best set's inner out-of-sample predictions (never on test),
      WITHOUT sample weights: the weights shape training, but a calibrated probability
      must be the plain frequency of class 1 (return-attribution weights favour large
      moves, so a weighted frequency is not a probability of profit)

Every trial is recorded: the deflated Sharpe ratio later needs the number of trials.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ..validation.splitters import PanelPurgedKFold
from .zoo import fit_model, make_model, predict_proba1, sample_params

EPS = 1e-6


def weighted_log_loss(y, p, w=None) -> float:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), EPS, 1 - EPS)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum())


class Calibrator:
    """Isotonic (default) or sigmoid (Platt) map from raw to calibrated probabilities."""

    def __init__(self, method: str = "isotonic"):
        self.method = method

    def fit(self, p, y, w=None):
        p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
        if self.method == "isotonic":
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y, sample_weight=w)
        else:
            self.m = LogisticRegression(C=1e6).fit(np.log(p / (1 - p)).reshape(-1, 1), y, sample_weight=w)
        return self

    def predict(self, p) -> np.ndarray:
        p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
        if self.method == "isotonic":
            return self.m.predict(p)
        return self.m.predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]


@dataclass
class OOSResult:
    prob: pd.Series                     # calibrated out-of-sample probability of class 1
    raw: pd.Series                      # before calibration
    fold: pd.Series                     # outer fold that produced each prediction
    trials: pd.DataFrame                # one row per (outer fold, candidate) with its inner log loss
    params: dict = field(default_factory=dict)   # chosen parameters per outer fold
    train_sets: dict = field(default_factory=dict)  # outer fold -> positions used for training (for the audit)

    @property
    def n_trials(self) -> int:
        return len(self.trials)


def inner_oos(name: str, params: dict, X: pd.DataFrame, y: np.ndarray, w: np.ndarray,
              events: pd.DataFrame, splitter, seed: int = 42) -> np.ndarray:
    """Out-of-sample predictions inside one training set (NaN where a row was never tested)."""
    out = np.full(len(X), np.nan)
    for tr, te in splitter.split(events):
        if len(np.unique(y[tr])) < 2:
            continue
        m = fit_model(make_model(name, params, seed), X.iloc[tr], y[tr], w[tr])
        out[te] = predict_proba1(m, X.iloc[te])
    return out


@dataclass
class TunedModel:
    """A model tuned and calibrated on one training set only."""
    model: object
    calibrator: Calibrator | None
    params: dict
    inner_log_loss: float
    trials: list

    def predict(self, X) -> tuple[np.ndarray, np.ndarray]:
        raw = predict_proba1(self.model, X)
        return raw, (self.calibrator.predict(raw) if self.calibrator is not None else raw)


def tune_and_fit(name: str, X: pd.DataFrame, y, w, events: pd.DataFrame, rng: np.random.Generator,
                 inner_splits: int = 3, n_trials: int = 12, calibrate: str | None = "isotonic",
                 embargo_days: int = 10, calendar: pd.DatetimeIndex | None = None,
                 seed: int = 42) -> TunedModel:
    """Random search scored by inner purged CV log loss, refit on all rows, calibrate on inner OOS predictions.

    Uses ONLY the rows given (one training set). events must be sorted by t0, aligned by position.
    """
    y = np.asarray(y, dtype=int)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    ev = events.reset_index(drop=True)
    inner = PanelPurgedKFold(n_splits=inner_splits, embargo_days=embargo_days, calendar=calendar)
    best_ll, best_p, best_in, trials = np.inf, None, None, []
    for j, params in enumerate(sample_params(name, n_trials, rng)):
        p_in = inner_oos(name, params, X, y, w, ev, inner, seed)
        ok = ~np.isnan(p_in)
        ll = weighted_log_loss(y[ok], p_in[ok], w[ok]) if ok.any() else np.inf
        trials.append({"trial": j, "params": json.dumps(params, sort_keys=True),
                       "inner_log_loss": ll, "inner_coverage": float(ok.mean())})
        if ll < best_ll:
            best_ll, best_p, best_in = ll, params, p_in
    model = fit_model(make_model(name, best_p, seed), X, y, w)
    calib = None
    if calibrate:
        ok = ~np.isnan(best_in)
        calib = Calibrator(calibrate).fit(best_in[ok], y[ok])   # unweighted: P(class 1), not a weighted share
    return TunedModel(model, calib, best_p, best_ll, trials)


def oos_predict(name: str, X: pd.DataFrame, y, w, events: pd.DataFrame, outer,
                inner_splits: int = 3, n_trials: int = 12, calibrate: str | None = "isotonic",
                embargo_days: int = 10, calendar: pd.DatetimeIndex | None = None,
                seed: int = 42, verbose: bool = False) -> OOSResult:
    """Nested-tuned, calibrated out-of-sample probabilities for every event (see module docstring).

    X, y, w and events are aligned by position; events must be sorted by t0 and carry t0, t1.
    """
    y = np.asarray(y, dtype=int)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    rng = np.random.default_rng(seed)
    raw = np.full(len(X), np.nan)
    cal = np.full(len(X), np.nan)
    fold = np.full(len(X), -1)
    trials, chosen, train_sets = [], {}, {}
    for k, (tr, te) in enumerate(outer.split(events)):
        tm = tune_and_fit(name, X.iloc[tr], y[tr], w[tr], events.iloc[tr], rng, inner_splits, n_trials,
                          calibrate, embargo_days, calendar, seed)
        raw[te], cal[te] = tm.predict(X.iloc[te])
        fold[te] = k
        chosen[k] = tm.params
        train_sets[k] = tr
        trials += [{"fold": k, **t, "chosen": t["params"] == json.dumps(tm.params, sort_keys=True)}
                   for t in tm.trials]
        if verbose:
            print(f"  fold {k}: train {len(tr):,}, test {len(te):,}, best inner log loss {tm.inner_log_loss:.4f}")
    idx = X.index
    return OOSResult(prob=pd.Series(cal, idx, name="prob"), raw=pd.Series(raw, idx, name="raw"),
                     fold=pd.Series(fold, idx, name="fold"), trials=pd.DataFrame(trials), params=chosen,
                     train_sets=train_sets)
