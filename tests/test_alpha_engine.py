import numpy as np
import pandas as pd

from egxml.alphas import operators as op
from egxml.alphas.engine import compute_alphas, event_alpha_features
from egxml.alphas.funnel import select_alphas
from egxml.alphas.inputs import build_inputs
from egxml.synthetic import random_walk_panel


def _inputs(n=6, days=400, seed=1):
    return build_inputs(random_walk_panel(n_tickers=n, n_days=days, seed=seed))


TOY = {
    "mom": lambda i: op.rank(op.delta(i.close, 5)),
    "rev": lambda i: -1 * op.ts_rank(i.returns, 10),
    "dup": lambda i: op.rank(op.delta(i.close, 5)) * 2,          # redundant with 'mom'
    "flat": lambda i: i.close * 0 + 1,                           # constant
    "holes": lambda i: i.close.where(pd.Series(i.close.index.day % 2 == 0, index=i.close.index), axis=0),  # ~50% missing
    "broken": lambda i: i.nonexistent,                           # raises
}


def test_engine_reports_failures_without_stopping():
    alphas, rep = compute_alphas(_inputs(), TOY)
    assert set(alphas) == {"mom", "rev", "dup", "flat", "holes"}
    assert not rep.set_index("alpha").loc["broken", "ok"]


def test_event_features_pick_value_at_t0():
    inp = _inputs()
    alphas, _ = compute_alphas(inp, {"mom": TOY["mom"]})
    d = inp.close.index[100]
    ev = pd.DataFrame({"ticker": ["S01", "S03"], "t0": [d, d]})
    f = event_alpha_features(alphas, ev)
    assert f["mom"].tolist() == [alphas["mom"].loc[d, "S01"], alphas["mom"].loc[d, "S03"]]


def test_funnel_drops_nan_constant_and_redundant():
    inp = _inputs()
    alphas, _ = compute_alphas(inp, {k: v for k, v in TOY.items() if k != "broken"})
    days = inp.close.index[60:390:5]
    ev = pd.DataFrame([(d, t) for d in days for t in inp.tickers], columns=["t0", "ticker"])
    X = event_alpha_features(alphas, ev)
    keep, log = select_alphas(X, alphas, budget=10)
    assert log.loc["holes", "stage_removed"] == "1 NaN rate"
    assert log.loc["flat", "stage_removed"] == "2 constant"
    assert "redundant" in str(log.loc["dup", "stage_removed"]) or "redundant" in str(log.loc["mom", "stage_removed"])
    assert "rev" in keep and len(keep) == 2


def test_adf_budget_uses_the_statistic_not_tied_p_values():
    """Both series are clearly stationary (p ~ 0); the budget must still prefer the faster-reverting one."""
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2010-01-01", periods=3000)

    def ar1(phi):
        e = rng.normal(size=(3000, 4))
        x = np.zeros_like(e)
        for t in range(1, 3000):
            x[t] = phi * x[t - 1] + e[t]
        return pd.DataFrame(x, index=idx, columns=list("ABCD"))

    panels = {"a_slow": ar1(0.95), "z_fast": ar1(0.0)}
    X = pd.DataFrame({k: v.stack().to_numpy()[:5000] for k, v in panels.items()})
    keep, log = select_alphas(X, panels, budget=1)
    assert (log["adf_p"].astype(float) < 1e-6).all()
    assert keep == ["z_fast"]
