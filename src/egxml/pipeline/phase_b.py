"""Phase B pipeline: meta-labeling, bet sizing, feature importance and the audit, on development data.

run_phase_b(dev, ...) -> PhaseBResult, and write_outputs(result, folder).

Steps
 1. events (CUSUM with direction + triple barrier) and the feature matrix
 2. rule primary (upward CUSUM = buy candidate) + meta-model, for three feature sets:
      main    = AFML + regime + all usable alphas (93)
      alpha33 = AFML + regime + the 33 alphas kept by the ADF budget (course-paper set)
      no_alpha= AFML + regime
 3. ML primary + nested meta-model (comparison), main feature set
 4. feature importance on the main meta task: MDI, MDA, clustered MDA, family MDA, SFI
 5. portfolios: every candidate / meta-filtered / meta-sized / ML + meta-sized,
    against equal-weight buy-and-hold and SMA200 of the eligible stocks; 2 cost levels; eras
 6. audit (audit/checks.py) of every artefact above
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit import AuditContext, AuditReport, run_audit
from ..backtest.portfolio import (active_average, bet_sizes, equal_weight, execution_returns,
                                  limit_day_entries, run_portfolio, strategy_table, target_weights,
                                  tradable_mask)
from ..labeling.weights import panel_sample_weights
from ..models.evaluate import reliability_table
from ..models.importance import feature_clusters, importance_table, mda, mdi, sfi
from ..models.meta import MetaResult, run_ml_meta, run_rule_meta
from ..validation.splitters import PanelPurgedKFold
from ..features.build import mask_extremes
from .dev_data import DevData, build_events, build_features, feature_matrix, run_fingerprint

ERAS = [("2010 - Nov 2016 (before the float)", None, "2016-11-02"),
        ("Nov 2016 - 2021", "2016-11-03", "2021-12-31"),
        ("2022 - 2023 (devaluations)", "2022-01-01", None)]


@dataclass
class PhaseBResult:
    fingerprint: dict
    events: pd.DataFrame
    X: pd.DataFrame
    families: dict
    alpha_lists: dict
    funnel: pd.DataFrame
    meta: dict[str, MetaResult]
    importance: dict[str, pd.DataFrame]
    clusters: dict
    strategies: dict[str, pd.DataFrame]          # cost label -> strategy table
    by_era: pd.DataFrame
    daily: dict[str, pd.DataFrame]
    audit: AuditReport
    n_trials: int
    extra: dict = field(default_factory=dict)


def git_fingerprint(repo: Path) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                                    capture_output=True, text=True).stdout.strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:  # noqa: BLE001
        return {"git_commit": "", "git_dirty": None}


def _bets(cands: pd.DataFrame, prob: pd.Series | None, mode: str, limit: np.ndarray, pb: dict) -> pd.DataFrame:
    size = np.ones(len(cands)) if prob is None else bet_sizes(prob, mode, pb["meta_threshold"], pb["bet_step"])
    size = np.where(limit, 0.0, size)
    return pd.DataFrame({"ticker": cands["ticker"].to_numpy(), "t0": cands["t0"].to_numpy(),
                         "t1": cands["t1"].to_numpy(), "size": size, "limit_day": limit})


def run_phase_b(dev: DevData, repo: Path | None = None, quick: bool = False, log=print,
                cache: Path | None = None) -> PhaseBResult:
    cfg, pb = dev.cfg, dev.cfg["phase_b"]
    model = "logreg" if quick else pb["model"]
    n_trials = 2 if quick else pb["tuning_trials"]
    cal = dev.index_close.index
    emb = cfg["validation"]["embargo_days"]
    kw = dict(n_splits=cfg["validation"]["n_splits"], inner_splits=pb["inner_splits"], n_trials=n_trials,
              embargo_days=emb, calendar=cal, threshold=pb["meta_threshold"], seed=cfg["seed"])

    # 1 ------------------------------------------------------------------ events and features
    if cache is not None and (cache / "X.parquet").exists():
        events = pd.read_parquet(cache / "events.parquet")
        X = pd.read_parquet(cache / "X.parquet")
        m = json.loads((cache / "meta.json").read_text())
        families, lists = m["families"], m["lists"]
        funnel = pd.read_csv(cache / "alpha_funnel.csv", index_col=0)
        log(f"features from cache: {X.shape}")
    else:
        events = build_events(dev)
        fm, funnel, lists = build_features(dev, events)
        X, families = fm.X, fm.families
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
            events.to_parquet(cache / "events.parquet")
            X.to_parquet(cache / "X.parquet")
            funnel.astype(str).to_csv(cache / "alpha_funnel.csv")
            (cache / "meta.json").write_text(json.dumps({"families": families, "lists": lists}, indent=1))
        log(f"events {len(events):,}, features {X.shape}")
    X, masked = mask_extremes(X)
    if len(masked):
        log(f"overflowing values set to missing: {masked.to_dict()}")
    trade = dev.trade_prices

    def weight_fn(e: pd.DataFrame) -> np.ndarray:
        return panel_sample_weights(trade, e, cfg["weights"]["time_decay_c"])["weight"].to_numpy()

    base_cols = families["afml"] + families["regime"]
    sets = {"main": base_cols + lists["alpha_all"], "alpha33": base_cols + lists["alpha33"], "no_alpha": base_cols}

    # 2-3 ----------------------------------------------------------------- meta-labeling
    import pickle

    def cached(key, fn):
        p = None if cache is None else cache / f"{key}_{model}_{n_trials}.pkl"
        if p is not None and p.exists():
            log(f"{key}: from cache")
            return pickle.loads(p.read_bytes())
        out = fn()
        if p is not None:
            p.write_bytes(pickle.dumps(out))
        return out

    meta: dict[str, MetaResult] = {}
    for name, cols in sets.items():
        log(f"rule meta [{name}] ({len(cols)} features)")
        meta[f"rule_{name}"] = cached(f"rule_{name}", lambda cols=cols, name=name: run_rule_meta(
            events, X[cols], weight_fn, model=model, name=f"rule_{name}", **kw))
    log("ML primary + nested meta [main]")
    meta["ml_main"] = cached("ml_main", lambda: run_ml_meta(events, X[sets["main"]], weight_fn, primary=model,
                                                            meta=model, name="ml_main", **kw))
    all_trials = pd.concat([m.trials.assign(run=k) for k, m in meta.items()], ignore_index=True)
    n_trials_total = len(all_trials) + 6          # + the strategy variants compared below

    # 4 ------------------------------------------------------------------ feature importance
    main = meta["rule_main"]
    cand = main.candidates
    Xc = X[sets["main"]][(events["cusum_side"] == 1).to_numpy()].reset_index(drop=True)
    yc, wc = cand["meta_label"].to_numpy(), cand["weight"].to_numpy()
    cv = PanelPurgedKFold(cfg["validation"]["n_splits"], emb, cal)
    imp_model = "logreg" if quick else "lgbm"
    log("feature importance: MDI, MDA, clustered MDA, SFI")
    clusters = feature_clusters(Xc)
    fam_groups = {"afml": families["afml"], "regime": families["regime"], "alpha": lists["alpha_all"]}
    imp = {"mdi": mdi(Xc, yc, wc, n_estimators=100 if quick else 400),
           "mda": mda(imp_model, Xc, yc, wc, cand, cv),
           "mda_clustered": mda(imp_model, Xc, yc, wc, cand, cv, groups=clusters),
           "mda_family": mda(imp_model, Xc, yc, wc, cand, cv, groups=fam_groups),
           "sfi": sfi(imp_model, Xc, yc, wc, cand, cv,
                      None if quick else {"n_estimators": 60, "num_leaves": 5, "min_child_samples": 300})}
    imp["table"] = importance_table(imp["mdi"], imp["mda"], imp["sfi"])
    imp["table"]["family"] = ["alpha" if c.startswith("alpha") else
                              "regime" if c in families["regime"] else "afml" for c in imp["table"].index]
    imp["table"]["alpha33"] = [c in lists["alpha33"] for c in imp["table"].index]
    imp["table"]["cluster"] = imp["table"].index.map({c: g for g, cs in clusters.items() for c in cs})

    # 5 ------------------------------------------------------------------ portfolios
    log("portfolio backtests")
    tickers = list(dev.prices)
    R = execution_returns(dev.prices, cal)
    tradable = tradable_mask(dev.prices, cal)
    start = pd.Timestamp(pb["dev_start"])
    lim = limit_day_entries(cand, trade, pb["limit_move"])
    ml = meta["ml_main"].candidates
    lim_ml = limit_day_entries(ml, trade, pb["limit_move"])
    bets = {"rule: every candidate": _bets(cand, None, "all", lim, pb),
            "rule + meta filter": _bets(cand, cand["meta_prob"], "filter", lim, pb),
            "rule + meta size": _bets(cand, cand["meta_prob"], "size", lim, pb),
            "ML primary + meta size": _bets(ml, ml["meta_prob"], "size", lim_ml, pb)}
    weights = {k: target_weights(active_average(b, cal, tickers), pb["max_positions"]) for k, b in bets.items()}
    elig = dev.eligible.reindex(index=cal, columns=tickers).fillna(False)
    closes = pd.DataFrame({t: d["close"] for t, d in dev.prices.items()}).reindex(cal)
    above = closes > closes.rolling(200, min_periods=200).mean()
    weights["buy & hold (equal weight, eligible)"] = equal_weight(elig)
    # same 1/N sleeves as buy-and-hold; a sleeve sits in cash while its stock is below its SMA200
    weights["SMA200 filter (equal weight, eligible)"] = equal_weight(elig).where(elig & above, 0.0)
    trials_of = {k: (n_trials_total if k in bets else 1) for k in weights}
    strategies, daily = {}, {}
    for label, cost in (("base", cfg["costs"]["per_side_bps_base"] / 1e4),
                        ("stress", cfg["costs"]["per_side_bps_stress"] / 1e4)):
        d = {k: run_portfolio(w, R, cost, start, tradable) for k, w in weights.items()}
        strategies[label] = strategy_table(d, trials_of)
        if label == "base":
            daily = d
    eras = []
    for era, a, b in ERAS:
        sub = {k: v.loc[a:b] for k, v in daily.items()}
        if min(len(v) for v in sub.values()) < 60:
            continue
        t = strategy_table(sub, trials_of)[["CAGR", "Sharpe", "max_DD", "exposure"]]
        eras.append(t.assign(era=era))
    by_era = pd.concat(eras).reset_index(names="strategy") if eras else pd.DataFrame()

    # 6 ------------------------------------------------------------------ audit
    log("audit")
    fp = {**run_fingerprint(cfg, dev), **(git_fingerprint(repo) if repo else {})}
    filled = {t: d["filled"] for t, d in dev.prices.items() if "filled" in d}
    cdate = pd.Timestamp(pb["causality_check_date"]) if not quick else cal[len(cal) // 2]

    def recompute(cut):
        fm2, _ = feature_matrix(dev, events, cut)
        return fm2.X[sets["main"]]

    ctx = AuditContext(cfg=cfg, holdout_start=dev.holdout_start, calendar=cal, prices=dev.prices,
                       last_price_date=dev.last_date, events=events, horizon=cfg["labeling"]["horizon_days"],
                       max_fill=pb["max_fill_days"], filled=filled or None, X=X[sets["main"]],
                       feature_recompute=recompute, causality_date=cdate, candidates=cand,
                       train_sets=main.extra["oos"].train_sets, trials=main.trials,
                       ml_audit=meta["ml_main"].extra["audit"], bets=bets, weights=weights, daily=daily, R=R,
                       tradable=tradable,
                       cost_per_side=cfg["costs"]["per_side_bps_base"] / 1e4, max_positions=pb["max_positions"],
                       n_trials_reported=n_trials_total, fingerprint=fp)
    audit = run_audit(ctx)
    log(f"audit: {audit.counts()} -> {'FINAL' if audit.final else 'NOT FINAL'}")
    return PhaseBResult(fp, events, X, families, lists, funnel, meta, imp, clusters, strategies, by_era, daily,
                        audit, n_trials_total, {"trials": all_trials, "weights": weights, "ctx": ctx})


def write_outputs(res: PhaseBResult, folder: str | Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    res.audit.write(folder)
    rows, curves, rel = [], [], []
    for k, m in res.meta.items():
        rows.append({"run": k, **{f"primary_{a}": b for a, b in m.report_primary.items()},
                     **{f"meta_{a}": b for a, b in m.report_meta.items() if not isinstance(b, dict)},
                     **{a: b for a, b in m.extra.items() if isinstance(b, float)}})
        curves.append(m.curve.assign(run=k))
        keep = [c for c in ("ticker", "t0", "t1", "ret", "bin", "meta_label", "meta_prob", "meta_raw", "fold",
                            "weight", "primary_prob") if c in m.candidates.columns]
        m.candidates[keep].to_parquet(folder / f"candidates_{k}.parquet")
        rel.append(reliability_table(m.candidates["meta_label"], m.candidates["meta_prob"]).assign(run=k))
    pd.DataFrame(rows).to_csv(folder / "meta_reports.csv", index=False)
    pd.concat(curves).to_csv(folder / "coverage_curves.csv", index=False)
    pd.concat(rel).to_csv(folder / "reliability.csv", index=False)
    for k, t in res.importance.items():
        t.to_csv(folder / f"importance_{k}.csv")
    (folder / "clusters.json").write_text(json.dumps(res.clusters, indent=1))
    for k, t in res.strategies.items():
        t.to_csv(folder / f"strategies_{k}.csv")
    res.by_era.to_csv(folder / "strategies_by_era.csv", index=False)
    pd.DataFrame({k: v["net"] for k, v in res.daily.items()}).to_parquet(folder / "daily_net_returns.parquet")
    res.extra["trials"].to_csv(folder / "trials.csv", index=False)
    res.funnel.to_csv(folder / "alpha_funnel.csv")
    (folder / "run.json").write_text(json.dumps({
        "fingerprint": res.fingerprint, "n_events": len(res.events),
        "n_candidates": int((res.events["cusum_side"] == 1).sum()), "n_trials_for_dsr": res.n_trials,
        "families": {k: len(v) for k, v in res.families.items()},
        "alpha_lists": {k: len(v) for k, v in res.alpha_lists.items()},
        "audit": {"final": res.audit.final, "counts": res.audit.counts()}}, indent=1, default=str))
    return folder
