"""Phase B6: the audit passes a clean synthetic run and every check fails on a broken artefact."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from egxml.audit import REGISTRY, run_audit
from egxml.config import load_config
from egxml.pipeline.dev_data import synthetic_development_data
from egxml.pipeline.phase_b import run_phase_b, write_outputs

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def clean():
    cfg = load_config(ROOT / "configs/egx_daily.yaml")
    dev = synthetic_development_data(cfg, n_tickers=20, n_days=1100, seed=4)
    res = run_phase_b(dev, quick=True, log=lambda *_: None)
    res.extra["ctx"].fingerprint.update({"git_commit": "abc123", "git_dirty": False})
    return res


def _status(ctx, cid):
    return {r.id: r for r in run_audit(ctx, only=[cid]).results}[cid]


def test_clean_run_is_final(clean, tmp_path):
    rep = run_audit(clean.extra["ctx"])
    bad = [(r.id, r.detail) for r in rep.results if r.status == "FAIL"]
    assert rep.final, bad
    assert len(rep.results) == len(REGISTRY) >= 30
    write_outputs(clean, tmp_path)
    assert (tmp_path / "audit.md").exists() and (tmp_path / "strategies_base.csv").exists()


def _first_ticker(c):
    return next(iter(c.prices))


def _filled(c, run):
    t = _first_ticker(c)
    f = pd.Series(False, index=c.prices[t].index)
    f.iloc[100:100 + run] = True
    c.filled = {t: f}


def _setcol(obj_name, col, fn):
    def br(c):
        df = getattr(c, obj_name)
        name = col(df) if callable(col) else col
        df[name] = fn(df, name)
    return br


def _each_daily(col, fn):
    def br(c):
        for v in c.daily.values():
            v[col] = fn(v[col])
    return br


def _limit_entries(c):
    for b in c.bets.values():
        b["limit_day"] = True
        b["size"] = 1.0



def _break_b7(c):
    s = next(k for k in c.daily if k in c.bets)
    pos = c.daily[s].attrs["positions"]
    t = c.tradable.copy()
    moved = pos.diff().abs() > 1e-12
    i, j = np.argwhere(moved.to_numpy())[0]
    t.loc[pos.index[i], pos.columns[j]] = False         # claim the stock did not trade when the position moved
    c.tradable = t


BREAK = {
    "D1": lambda c: c.prices.update({_first_ticker(c): pd.concat([c.prices[_first_ticker(c)],
                                                                   c.prices[_first_ticker(c)].iloc[[5]]])}),
    "D2": lambda c: c.prices[_first_ticker(c)].iloc.__setitem__((10, 3), 0.0),
    "D3": lambda c: [d.iloc.__setitem__((slice(0, len(d) // 20), 1), d["close"].iloc[:len(d) // 20] * 0.5)
                     for d in c.prices.values()],
    "D4": lambda c: c.prices[_first_ticker(c)].iloc.__setitem__((50, 3), c.prices[_first_ticker(c)]["close"].iloc[50] * 2),
    "D5": lambda c: _filled(c, c.max_fill + 2),
    "H1": lambda c: setattr(c, "last_price_date", c.holdout_start),
    "H2": lambda c: c.events.loc.__setitem__((0, "t1"), c.holdout_start + pd.Timedelta(days=3)),
    "H3": lambda c: c.daily.update({k: v.set_axis(v.index + pd.Timedelta(days=400)) for k, v in c.daily.items()}),
    "L1": lambda c: c.events.loc.__setitem__((0, "t1"), c.events.loc[0, "t0"]),
    "L2": lambda c: c.events.loc.__setitem__((0, "t1"), c.calendar[c.calendar.get_loc(c.events.loc[0, "t0"]) + 40]),
    "L3": lambda c: c.events.loc.__setitem__((0, "bin"), -c.events.loc[0, "bin"]),
    "L4": lambda c: c.events.loc.__setitem__((0, "trgt"), 0.0),
    "L5": lambda c: c.events.loc.__setitem__((0, "ret"), c.events.loc[0, "ret"] + 0.01),
    "W1": lambda c: c.candidates.loc.__setitem__((0, "weight"), -1.0),
    "W2": _setcol("candidates", "weight", lambda d, k: d[k] * 2),
    "W3": lambda c: c.candidates.loc.__setitem__((0, "weight"), c.candidates["weight"].sum()),
    "F1": lambda c: c.X.iloc.__setitem__((0, 0), np.inf),
    "F2": _setcol("X", lambda d: d.columns[0], lambda d, k: np.nan),
    "F3": _setcol("X", lambda d: d.columns[1], lambda d, k: 1.0),
    "F4": lambda c: setattr(c, "feature_recompute", (lambda f: (lambda cut: f(cut).assign(**{
        f(cut).columns[0]: f(cut)[f(cut).columns[0]] + 1})))(c.feature_recompute)),
    "C1": lambda c: c.candidates.loc.__setitem__((0, "meta_prob"), np.nan),
    "C2": lambda c: c.train_sets.update({0: np.r_[c.train_sets[0], np.flatnonzero(c.candidates["fold"].to_numpy() == 0)[:5]]}),
    "C3": lambda c: c.candidates.loc.__setitem__(
        (c.candidates.index[c.candidates["t0"].duplicated(keep=False)][0], "fold"), 99),
    "C4": _setcol("trials", "chosen", lambda d, k: True),
    "M1": lambda c: c.candidates.loc.__setitem__((0, "meta_label"), 1 - c.candidates.loc[0, "meta_label"]),
    "M2": _setcol("candidates", "meta_prob", lambda d, k: 1.0 - d["meta_label"]),
    "M3": lambda c: c.ml_audit.update({0: {"train": np.r_[c.ml_audit[0]["train"], c.ml_audit[0]["test"][:3]],
                                           "test": c.ml_audit[0]["test"]}}),
    "B1": _each_daily("gross", lambda x: x + 0.001),
    "B2": _each_daily("cost", lambda x: x * 2 + 1e-6),
    "B3": lambda c: c.weights.update({k: w * 3 + 0.01 for k, w in c.weights.items()}),
    "B4": _limit_entries,
    "B5": lambda c: c.weights.update({k: w.shift(-3).fillna(0.0) for k, w in c.weights.items() if k in c.bets}),
    "B7": _break_b7,
    "B6": lambda c: setattr(c, "daily", {k: v for k, v in c.daily.items() if "SMA200" not in k}),
    "R1": lambda c: setattr(c, "n_trials_reported", 1),
    "R2": lambda c: c.fingerprint.update({"git_commit": ""}),
    "R3": lambda c: c.fingerprint.update({"git_dirty": True}),
}
WARN_ONLY = {"W3", "F2", "F3", "M2", "R3"}


def test_every_check_has_a_breaker():
    assert set(BREAK) == {cid for cid, *_ in REGISTRY}


@pytest.mark.parametrize("cid", sorted(BREAK))
def test_check_catches_broken_artefact(clean, cid):
    ctx = copy.deepcopy(clean.extra["ctx"])
    if cid == "D5":
        _filled(ctx, ctx.max_fill)
        assert _status(ctx, cid).status == "PASS"
    BREAK[cid](ctx)
    r = _status(ctx, cid)
    expected = {"WARN", "FAIL"} if cid in WARN_ONLY else {"FAIL"}
    assert r.status in expected, (cid, r.status, r.detail)


def test_crashing_check_is_a_failure(clean):
    ctx = copy.deepcopy(clean.extra["ctx"])
    ctx.events = ctx.events.drop(columns=["ret"])
    assert _status(ctx, "L3").status == "FAIL"
