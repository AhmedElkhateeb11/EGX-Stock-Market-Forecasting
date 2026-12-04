"""Automated audit: every artefact a result depends on is checked before the result is called final.

Each check reads an AuditContext and returns PASS, WARN, FAIL or SKIP (artefact not
produced in this run). A run with any FAIL is not final (run_audit -> AuditReport.final).
Every check has a unit test that feeds it a deliberately broken artefact
(tests/test_audit.py), so a check that can never fail is caught too.

Areas: D data, H holdout lock, L labels, W sample weights, F features, C cross-validation,
M meta-labeling, B backtest, R statistics and reproducibility.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ..backtest.portfolio import active_average, actual_positions, target_weights
from ..validation.splitters import leakage_report


@dataclass
class CheckResult:
    id: str
    area: str
    title: str
    status: str
    detail: str = ""


@dataclass
class AuditContext:
    cfg: dict
    holdout_start: pd.Timestamp
    calendar: pd.DatetimeIndex
    prices: dict[str, pd.DataFrame]                       # development prices (aligned, cut)
    last_price_date: pd.Timestamp                         # latest date among ALL loaded series
    events: pd.DataFrame                                  # development events (ticker, t0, t1, trgt, ret, bin, ...)
    horizon: int = 10
    max_fill: int = 5
    filled: dict[str, pd.Series] | None = None            # ticker -> bool series of filled no-trade days
    X: pd.DataFrame | None = None                         # features aligned to events
    feature_recompute: Callable[[pd.Timestamp], pd.DataFrame] | None = None   # cut date -> X with data cut there
    causality_date: pd.Timestamp | None = None
    candidates: pd.DataFrame | None = None                # rule-meta proposals with meta_prob, fold, weight
    train_sets: dict | None = None                        # outer fold -> training positions in candidates
    trials: pd.DataFrame | None = None
    ml_audit: dict | None = None                          # nested ML primary: fold -> {"train", "test"} positions in events
    bets: dict[str, pd.DataFrame] | None = None           # strategy -> bets (ticker, t0, t1, size, limit_day)
    weights: dict[str, pd.DataFrame] | None = None        # strategy -> daily target weights
    daily: dict[str, pd.DataFrame] | None = None          # strategy -> run_portfolio output
    R: pd.DataFrame | None = None                         # execution returns used by the backtest
    tradable: pd.DataFrame | None = None                  # date x ticker: the stock traded that day
    cost_per_side: float = 0.0015
    max_positions: int = 20
    n_trials_reported: int | None = None                  # trial count used in the reported DSR
    fingerprint: dict = field(default_factory=dict)


REGISTRY: list[tuple[str, str, str, Callable[[AuditContext], tuple[str, str]]]] = []


def check(cid: str, area: str, title: str):
    def deco(fn):
        REGISTRY.append((cid, area, title, fn))
        return fn
    return deco


def _ok(cond: bool, detail: str = "", warn: bool = False) -> tuple[str, str]:
    return ("PASS" if cond else ("WARN" if warn else "FAIL")), detail


# ------------------------------------------------------------------------------------ D data
@check("D1", "data", "price index unique and increasing for every stock")
def _d1(c):
    bad = [t for t, d in c.prices.items() if not (d.index.is_monotonic_increasing and d.index.is_unique)]
    return _ok(not bad, f"{len(bad)} bad: {bad[:5]}")


@check("D2", "data", "no zero or negative prices")
def _d2(c):
    bad = [t for t, d in c.prices.items() if (d[["open", "high", "low", "close"]] <= 0).any().any()]
    return _ok(not bad, f"{len(bad)} stocks: {bad[:5]}")


@check("D3", "data", "low <= open, close <= high (share of violating rows)")
def _d3(c):
    n = v = 0
    for d in c.prices.values():
        x = d.dropna(subset=["close"])
        n += len(x)
        v += int(((x["low"] > x[["open", "close"]].min(axis=1) + 1e-9) |
                  (x["high"] < x[["open", "close"]].max(axis=1) - 1e-9)).sum())
    share = v / max(n, 1)
    return ("PASS" if share == 0 else "WARN" if share < 0.01 else "FAIL"), f"{v:,} of {n:,} rows ({share:.3%})"


@check("D4", "data", "no daily move beyond 35% in repaired prices")
def _d4(c):
    worst = max(float(d["close"].pct_change(fill_method=None).abs().max()) for d in c.prices.values())
    return _ok(worst <= 0.35, f"largest |return| {worst:.1%}")


@check("D5", "data", "filled no-trade runs never longer than the limit")
def _d5(c):
    if not c.filled:
        return "SKIP", "no fill flags"
    longest = 0
    for f in c.filled.values():
        run = (f != f.shift()).cumsum()
        longest = max(longest, int(f.groupby(run).sum().max()) if len(f) else 0)
    return _ok(longest <= c.max_fill, f"longest filled run {longest} days (limit {c.max_fill})")


# ------------------------------------------------------------------------------------ H holdout
@check("H1", "holdout", "no price on or after the holdout start was loaded")
def _h1(c):
    return _ok(c.last_price_date < c.holdout_start, f"last price {c.last_price_date.date()}, holdout {c.holdout_start.date()}")


@check("H2", "holdout", "every development label ends before the holdout")
def _h2(c):
    late = int((pd.DatetimeIndex(c.events["t1"]) >= c.holdout_start).sum())
    return _ok(late == 0, f"{late} labels reach the holdout")


@check("H3", "holdout", "no backtest day on or after the holdout start")
def _h3(c):
    if not c.daily:
        return "SKIP", ""
    last = max(d.index.max() for d in c.daily.values())
    return _ok(last < c.holdout_start, f"last backtest day {last.date()}")


# ------------------------------------------------------------------------------------ L labels
@check("L1", "labels", "every label ends after it starts")
def _l1(c):
    bad = int((pd.DatetimeIndex(c.events["t1"]) <= pd.DatetimeIndex(c.events["t0"])).sum())
    return _ok(bad == 0, f"{bad} events with t1 <= t0")


@check("L2", "labels", "no label lasts longer than the vertical barrier (stock's own trading days)")
def _l2(c):
    bad = too_long = 0
    for t, g in c.events.groupby("ticker", sort=False):
        own = c.prices[t]["close"].dropna().index          # the stock's own trading days (as labelled)
        a = own.get_indexer(pd.DatetimeIndex(g["t0"]))
        b = own.get_indexer(pd.DatetimeIndex(g["t1"]))
        bad += int(((a < 0) | (b < 0)).sum())
        too_long += int(((b - a) > c.horizon).sum())
    return _ok(bad == 0 and too_long == 0, f"{bad} dates not on the stock's calendar, {too_long} labels longer than "
                                           f"{c.horizon} trading days")


@check("L3", "labels", "label = sign of the barrier return")
def _l3(c):
    bad = int((np.sign(c.events["ret"]).astype(int) != c.events["bin"]).sum())
    return _ok(bad == 0, f"{bad} mismatches")


@check("L4", "labels", "barrier widths positive and finite")
def _l4(c):
    t = c.events["trgt"]
    bad = int((~np.isfinite(t) | (t <= 0)).sum())
    return _ok(bad == 0, f"{bad} bad widths")


@check("L5", "labels", "barrier return matches the prices")
def _l5(c):
    errs = []
    for t, g in c.events.groupby("ticker", sort=False):
        cl = c.prices[t]["close"]
        r = cl.reindex(pd.DatetimeIndex(g["t1"])).to_numpy() / cl.reindex(pd.DatetimeIndex(g["t0"])).to_numpy() - 1
        errs.append(np.abs(r - g["ret"].to_numpy()))
    e = np.concatenate(errs) if errs else np.array([0.0])
    return _ok(np.nanmax(e) < 1e-9 and not np.isnan(e).any(), f"max error {np.nanmax(e):.2e}")


# ------------------------------------------------------------------------------------ W weights
@check("W1", "weights", "sample weights finite and non-negative")
def _w1(c):
    if c.candidates is None:
        return "SKIP", ""
    w = c.candidates["weight"]
    return _ok(bool(np.isfinite(w).all() and (w >= 0).all()), f"min {w.min():.3g}")


@check("W2", "weights", "sample weights average 1")
def _w2(c):
    if c.candidates is None:
        return "SKIP", ""
    m = float(c.candidates["weight"].mean())
    return _ok(abs(m - 1) < 0.01, f"mean {m:.4f}")


@check("W3", "weights", "no single sample dominates (max weight / mean < 50)")
def _w3(c):
    if c.candidates is None:
        return "SKIP", ""
    w = c.candidates["weight"]
    r = float(w.max() / w.mean())
    return _ok(r < 50, f"max / mean = {r:.1f}", warn=True)


# ------------------------------------------------------------------------------------ F features
@check("F1", "features", "no infinite or overflowing feature values (|x| > 1e10)")
def _f1(c):
    if c.X is None:
        return "SKIP", ""
    a = c.X.to_numpy(float)
    n = int((np.isinf(a) | (np.abs(np.nan_to_num(a)) > 1e10)).sum())
    return _ok(n == 0, f"{n} bad values")


@check("F2", "features", "no feature missing on more than half of the events")
def _f2(c):
    if c.X is None:
        return "SKIP", ""
    m = c.X.isna().mean()
    bad = m[m > 0.5]
    return _ok(bad.empty, f"{len(bad)} features: {list(bad.index[:5])}; worst {m.max():.1%}", warn=True)


@check("F3", "features", "no constant feature")
def _f3(c):
    if c.X is None:
        return "SKIP", ""
    const = [k for k in c.X.columns if c.X[k].nunique(dropna=True) <= 1]
    return _ok(not const, f"{const[:5]}", warn=True)


@check("F4", "features", "features unchanged when all data after a date is removed (real data)")
def _f4(c):
    if c.X is None or c.feature_recompute is None or c.causality_date is None:
        return "SKIP", "no recompute function"
    cut = c.causality_date
    X2 = c.feature_recompute(cut)
    rows = X2.index.intersection(c.X.index[pd.DatetimeIndex(c.events["t0"]) <= cut])
    if len(rows) == 0:
        return "FAIL", "no events before the cut date"
    a = c.X.loc[rows, X2.columns].to_numpy(float)
    b = X2.loc[rows].to_numpy(float)
    same = np.isclose(a, b, rtol=1e-7, atol=1e-10, equal_nan=True)
    bad = list(X2.columns[~same.all(axis=0)])
    return _ok(not bad, f"{len(rows):,} events checked at cut {cut.date()}; changed: {bad[:6]}")


# ------------------------------------------------------------------------------------ C cross-validation
@check("C1", "cv", "every proposed trade has exactly one out-of-sample prediction")
def _c1(c):
    if c.candidates is None:
        return "SKIP", ""
    p, f = c.candidates["meta_prob"], c.candidates["fold"]
    ok = p.notna().all() and (f >= 0).all() and p.between(0, 1).all()
    return _ok(bool(ok), f"{int(p.isna().sum())} missing, {int((f < 0).sum())} without fold")


@check("C2", "cv", "no training label overlaps its test window plus embargo")
def _c2(c):
    if c.candidates is None or not c.train_sets:
        return "SKIP", ""
    emb = c.cfg["validation"]["embargo_days"]
    worst = 0
    for k, tr in c.train_sets.items():
        te = np.flatnonzero(c.candidates["fold"].to_numpy() == k)
        rep = leakage_report(c.candidates, np.asarray(tr), te, emb, c.calendar)
        worst = max(worst, rep["n_overlapping"] + rep["shared_rows"])
    return _ok(worst == 0, f"max overlapping training events in a fold: {worst}")


@check("C3", "cv", "events of one date never split across test folds")
def _c3(c):
    if c.candidates is None:
        return "SKIP", ""
    n = int(c.candidates.groupby("t0")["fold"].nunique().gt(1).sum())
    return _ok(n == 0, f"{n} dates split")


@check("C4", "cv", "tuning trials logged, one chosen per fold")
def _c4(c):
    if c.trials is None or c.candidates is None:
        return "SKIP", ""
    folds = set(c.candidates["fold"].unique())
    chosen = c.trials.groupby("fold")["chosen"].sum() if "chosen" in c.trials else pd.Series(dtype=int)
    ok = len(c.trials) > 0 and set(chosen.index) == folds and (chosen == 1).all()
    return _ok(bool(ok), f"{len(c.trials)} trials over {len(folds)} folds")


# ------------------------------------------------------------------------------------ M meta-labeling
@check("M1", "meta", "meta-label = 1 exactly when the long trade made money")
def _m1(c):
    if c.candidates is None:
        return "SKIP", ""
    bad = int(((c.candidates["ret"] > 0).astype(int) != c.candidates["meta_label"]).sum())
    return _ok(bad == 0, f"{bad} mismatches")


@check("M2", "meta", "calibrated meta probabilities beat the base rate on Brier score")
def _m2(c):
    if c.candidates is None:
        return "SKIP", ""
    y, p = c.candidates["meta_label"].to_numpy(float), c.candidates["meta_prob"].to_numpy(float)
    b, b0 = float(np.mean((p - y) ** 2)), float(np.mean((y.mean() - y) ** 2))
    return _ok(b <= b0, f"Brier {b:.4f} vs base {b0:.4f}", warn=True)


@check("M3", "meta", "nested ML primary never trained on its test fold")
def _m3(c):
    if not c.ml_audit:
        return "SKIP", ""
    emb = c.cfg["validation"]["embargo_days"]
    worst = 0
    for s in c.ml_audit.values():
        rep = leakage_report(c.events, np.asarray(s["train"]), np.asarray(s["test"]), emb, c.calendar)
        worst = max(worst, rep["n_overlapping"] + rep["shared_rows"])
    return _ok(worst == 0, f"max overlap {worst}")


# ------------------------------------------------------------------------------------ B backtest
def _strategies(c):
    return [] if not c.daily else list(c.daily)


@check("B1", "backtest", "P&L = yesterday's weights x today's open-to-open returns")
def _b1(c):
    if not c.daily or c.R is None:
        return "SKIP", ""
    worst = 0.0
    for s in _strategies(c):
        g = (actual_positions(c.weights[s], c.R, c.tradable) * c.R).sum(axis=1).reindex(c.daily[s].index)
        worst = max(worst, float((g - c.daily[s]["gross"]).abs().max()))
    return _ok(worst < 1e-10, f"max difference {worst:.2e}")


@check("B2", "backtest", "costs = cost per side x every change of weight")
def _b2(c):
    if not c.daily or c.R is None:
        return "SKIP", ""
    worst = 0.0
    for s in _strategies(c):
        W = actual_positions(c.weights[s], c.R, c.tradable)
        t = W.diff().abs()
        t.iloc[0] = W.iloc[0].abs()
        cost = (t.sum(axis=1) * c.cost_per_side).reindex(c.daily[s].index)
        worst = max(worst, float((cost - c.daily[s]["cost"]).abs().max()))
    return _ok(worst < 1e-10, f"max difference {worst:.2e}")


@check("B3", "backtest", "long-only and gross exposure never above 100%")
def _b3(c):
    if not c.weights:
        return "SKIP", ""
    mn = min(float(w.min().min()) for w in c.weights.values())
    mx = max(float(w.sum(axis=1).max()) for w in c.weights.values())
    return _ok(mn >= -1e-12 and mx <= 1 + 1e-9, f"min weight {mn:.3g}, max gross {mx:.4f}")


@check("B4", "backtest", "no entry on a limit-move signal day")
def _b4(c):
    if not c.bets:
        return "SKIP", ""
    bad = sum(int(((b["limit_day"]) & (b["size"] > 0)).sum()) for b in c.bets.values())
    return _ok(bad == 0, f"{bad} bets entered on limit days")


@check("B5", "backtest", "weights on a day use only bets known by that day's close")
def _b5(c):
    if not c.bets or not c.weights:
        return "SKIP", ""
    rng = np.random.default_rng(0)
    worst = 0.0
    for s, b in c.bets.items():
        W = c.weights[s]
        for d in rng.choice(W.index[len(W) // 5:], size=min(5, len(W)), replace=False):
            past = b[pd.DatetimeIndex(b["t0"]) <= d]
            avg = active_average(past, W.index[W.index <= d], list(W.columns))
            w2 = target_weights(avg, c.max_positions).loc[d]
            worst = max(worst, float((w2 - W.loc[d]).abs().max()))
    return _ok(worst < 1e-12, f"max difference {worst:.2e}")


@check("B7", "backtest", "positions change only on days the stock traded")
def _b7(c):
    if not c.daily or c.tradable is None:
        return "SKIP", ""
    bad = 0
    for s in _strategies(c):
        pos = c.daily[s].attrs.get("positions")
        if pos is None:
            return "FAIL", f"{s}: positions not recorded"
        t = c.tradable.reindex(index=pos.index, columns=pos.columns).fillna(False)
        bad += int(((pos.diff().abs() > 1e-12) & ~t).to_numpy().sum())
    return _ok(bad == 0, f"{bad} position changes on days without trading")


@check("B6", "backtest", "buy-and-hold and SMA200 baselines reported")
def _b6(c):
    if not c.daily:
        return "SKIP", ""
    names = " ".join(c.daily).lower()
    return _ok("buy" in names and "sma200" in names, f"strategies: {list(c.daily)}")


# ------------------------------------------------------------------------------------ R stats / reproducibility
@check("R1", "stats", "deflated Sharpe ratio counts every tuning trial")
def _r1(c):
    if c.trials is None or c.n_trials_reported is None:
        return "SKIP", ""
    return _ok(c.n_trials_reported >= len(c.trials), f"reported {c.n_trials_reported}, logged {len(c.trials)}")


@check("R2", "repro", "run fingerprint recorded (config, data, code)")
def _r2(c):
    need = {"config_hash", "data_hash", "git_commit"}
    miss = need - set(k for k, v in c.fingerprint.items() if v)
    return _ok(not miss, f"missing {sorted(miss)}" if miss else f"commit {c.fingerprint.get('git_commit', '')[:8]}")


@check("R3", "repro", "code committed (no uncommitted changes)")
def _r3(c):
    dirty = c.fingerprint.get("git_dirty")
    if dirty is None:
        return "SKIP", ""
    return _ok(not dirty, "uncommitted changes in the working tree" if dirty else "clean", warn=True)


# ------------------------------------------------------------------------------------ runner
@dataclass
class AuditReport:
    results: list[CheckResult]

    @property
    def final(self) -> bool:
        return not any(r.status == "FAIL" for r in self.results)

    def counts(self) -> dict:
        return pd.Series([r.status for r in self.results]).value_counts().to_dict()

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(r) for r in self.results])

    def write(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        t = self.table()
        (folder / "audit.json").write_text(json.dumps({"final": self.final, "counts": self.counts(),
                                                       "checks": t.to_dict("records")}, indent=1))
        lines = [f"# Audit: {'FINAL' if self.final else 'NOT FINAL (at least one check failed)'}", "",
                 " / ".join(f"{k}: {v}" for k, v in self.counts().items()), "",
                 "| id | area | check | status | detail |", "|---|---|---|---|---|"]
        lines += [f"| {r.id} | {r.area} | {r.title} | **{r.status}** | {r.detail.replace('|', '/')} |" for r in self.results]
        (folder / "audit.md").write_text("\n".join(lines) + "\n")


def run_audit(ctx: AuditContext, only: list[str] | None = None) -> AuditReport:
    out = []
    for cid, area, title, fn in REGISTRY:
        if only and cid not in only:
            continue
        try:
            status, detail = fn(ctx)
        except Exception as e:  # noqa: BLE001 - a crashing check is a failed check
            status, detail = "FAIL", f"check crashed: {type(e).__name__}: {e}"
        out.append(CheckResult(cid, area, title, status, detail))
    return AuditReport(out)
