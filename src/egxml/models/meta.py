"""Meta-labeling (AFML ch. 3.6): a primary signal proposes trades, a second model decides
whether each one is worth taking and how much to bet.

Long-only, so the primary only ever proposes buys and the meta-label is
    1 if the proposed long trade made money (triple-barrier return > 0), else 0.

Two primaries:

rule  (main)  every upward CUSUM event is a buy candidate: the price has just run up by
              more than k daily volatilities. Nothing is fitted for the primary, so the
              meta-model is simply trained out of sample on the candidates.

ml   (comparison, as in the course paper)  a classifier predicts the triple-barrier
              direction of every event; it proposes a buy when P(up) > 0.5. The
              meta-model uses the primary's probability as a feature, which creates a
              stacking leak if done in one pass: the primary predictions the meta-model
              trains on would come from primary models that were fitted on the meta
              test fold. Here everything is NESTED in each outer fold:

                outer training events
                  -> inner purged k-fold: primary out-of-sample probabilities for these events
                  -> primary refit on all of them: probabilities for the outer test events
                  -> meta-model tuned and calibrated on the outer-training buy proposals
                outer test events: primary probability -> buy proposal -> meta probability

              so no number used for a test event comes from a model that saw it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from ..validation.splitters import PanelPurgedKFold
from .cv import OOSResult, inner_oos, oos_predict, tune_and_fit
from .evaluate import classification_report, coverage_curve, within_fold_auc
from .zoo import fit_model, make_model, predict_proba1

WeightFn = Callable[[pd.DataFrame], np.ndarray]


def meta_labels(ret, side=1) -> np.ndarray:
    return (np.asarray(side) * np.asarray(ret, dtype=float) > 0).astype(int)


def rule_candidates(events: pd.DataFrame, rule: str = "up_cusum") -> np.ndarray:
    if rule == "up_cusum":
        return (events["cusum_side"] == 1).to_numpy()
    if rule == "all":
        return np.ones(len(events), dtype=bool)
    raise ValueError(f"unknown rule {rule!r}")


@dataclass
class MetaResult:
    name: str
    candidates: pd.DataFrame                  # proposed trades: ticker, t0, t1, ret, meta_label, meta_prob, fold
    report_primary: dict                      # taking every proposed trade
    report_meta: dict                         # meta-model on the proposed trades
    curve: pd.DataFrame                       # coverage vs precision / mean return
    trials: pd.DataFrame                      # every tuning trial (for the deflated Sharpe ratio)
    extra: dict = field(default_factory=dict)


def _primary_report(ret: np.ndarray) -> dict:
    y = (ret > 0).astype(int)
    return {"n": int(len(y)), "precision": float(y.mean()) if len(y) else np.nan,
            "mean_ret": float(ret.mean()) if len(ret) else np.nan}


def run_rule_meta(events: pd.DataFrame, X: pd.DataFrame, weight_fn: WeightFn, model: str = "lgbm",
                  rule: str = "up_cusum", n_splits: int = 5, inner_splits: int = 3, n_trials: int = 12,
                  embargo_days: int = 10, calendar=None, threshold: float = 0.5, seed: int = 42,
                  name: str | None = None, verbose: bool = False) -> MetaResult:
    mask = rule_candidates(events, rule)
    cand = events[mask].reset_index(drop=True)
    Xc = X[mask].reset_index(drop=True)
    y = meta_labels(cand["ret"])
    w = np.asarray(weight_fn(cand), dtype=float)
    res: OOSResult = oos_predict(model, Xc, y, w, cand, PanelPurgedKFold(n_splits, embargo_days, calendar),
                                 inner_splits, n_trials, "isotonic", embargo_days, calendar, seed, verbose)
    cand = cand.assign(meta_label=y, meta_prob=res.prob.to_numpy(), meta_raw=res.raw.to_numpy(),
                       fold=res.fold.to_numpy(), weight=w)
    rep = {**classification_report(y, cand["meta_prob"], None, threshold),
           **within_fold_auc(y, cand["meta_prob"], cand["fold"])}
    return MetaResult(name or f"rule:{rule}/{model}", cand, _primary_report(cand["ret"].to_numpy()), rep,
                      coverage_curve(y, cand["meta_prob"], cand["ret"]), res.trials,
                      {"oos": res})


def run_ml_meta(events: pd.DataFrame, X: pd.DataFrame, weight_fn: WeightFn, primary: str = "lgbm",
                meta: str = "lgbm", n_splits: int = 5, inner_splits: int = 3, n_trials: int = 12,
                embargo_days: int = 10, calendar=None, threshold: float = 0.5, seed: int = 42,
                name: str | None = None, verbose: bool = False) -> MetaResult:
    """Nested ML primary + meta-model (see module docstring). The primary uses fixed default parameters."""
    rng = np.random.default_rng(seed)
    ev = events.reset_index(drop=True)
    Xa = X.reset_index(drop=True)
    y_dir = (ev["bin"] > 0).astype(int).to_numpy()
    w_all = np.asarray(weight_fn(ev), dtype=float)
    p_prim = np.full(len(ev), np.nan)
    p_meta = np.full(len(ev), np.nan)
    fold = np.full(len(ev), -1)
    trials, audit = [], {}
    for k, (tr, te) in enumerate(PanelPurgedKFold(n_splits, embargo_days, calendar).split(ev)):
        ev_tr = ev.iloc[tr].reset_index(drop=True)
        inner = PanelPurgedKFold(inner_splits, embargo_days, calendar)
        p_tr = inner_oos(primary, {}, Xa.iloc[tr], y_dir[tr], w_all[tr], ev_tr, inner, seed)
        prim = fit_model(make_model(primary, {}, seed), Xa.iloc[tr], y_dir[tr], w_all[tr])
        p_te = predict_proba1(prim, Xa.iloc[te])
        p_prim[te], fold[te] = p_te, k

        long_tr = np.nan_to_num(p_tr, nan=0.0) > 0.5
        m_ev = ev_tr[long_tr].reset_index(drop=True)
        m_X = Xa.iloc[tr][long_tr].assign(primary_prob=p_tr[long_tr]).reset_index(drop=True)
        m_y = meta_labels(m_ev["ret"])
        m_w = np.asarray(weight_fn(m_ev), dtype=float)
        tm = tune_and_fit(meta, m_X, m_y, m_w, m_ev, rng, inner_splits, n_trials, "isotonic",
                          embargo_days, calendar, seed)
        long_te = p_te > 0.5
        if long_te.any():
            te_X = Xa.iloc[te][long_te].assign(primary_prob=p_te[long_te])
            p_meta[te[long_te]] = tm.predict(te_X)[1]
        trials += [{"fold": k, **t} for t in tm.trials]
        audit[k] = {"train": tr, "test": te}
        if verbose:
            print(f"  fold {k}: primary longs in test {long_te.mean():.0%}, meta inner log loss {tm.inner_log_loss:.4f}")

    prop = p_prim > 0.5
    cand = ev[prop].reset_index(drop=True).assign(primary_prob=p_prim[prop], meta_prob=p_meta[prop],
                                                   fold=fold[prop])
    cand["meta_label"] = meta_labels(cand["ret"])
    cand["weight"] = np.asarray(weight_fn(cand), dtype=float)
    from sklearn.metrics import roc_auc_score
    extra = {"primary_auc": float(roc_auc_score(y_dir, p_prim)),
             "primary_auc_within_fold": within_fold_auc(y_dir, p_prim, fold)["auc_within_fold"],
             "primary_coverage": float(prop.mean()),
             "audit": audit, "primary_prob_all": pd.Series(p_prim, index=ev.index)}
    rep = {**classification_report(cand["meta_label"], cand["meta_prob"], None, threshold),
           **within_fold_auc(cand["meta_label"], cand["meta_prob"], cand["fold"])}
    return MetaResult(name or f"ml:{primary}+{meta}", cand, _primary_report(cand["ret"].to_numpy()), rep,
                      coverage_curve(cand["meta_label"], cand["meta_prob"], cand["ret"]),
                      pd.DataFrame(trials), extra)
