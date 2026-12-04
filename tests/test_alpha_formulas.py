"""The 100 implemented alphas: every one computes, none looks ahead, a few are hand-checked."""
import numpy as np
import pandas as pd
import pytest

from egxml.alphas import operators as op
from egxml.alphas.engine import compute_alphas
from egxml.alphas.formulas import ALPHAS, UNAVAILABLE
from egxml.alphas.inputs import build_inputs
from egxml.synthetic import random_walk_panel

N_DAYS, CUT = 420, 330


def _snapshot(tickers):
    sectors = ["A"] * 4 + ["B"] * 4 + ["C"] * 4
    industries = ["a1"] * 3 + ["a2"] * 3 + ["b1"] * 3 + ["c1"] * 3
    return pd.DataFrame({"name": tickers, "sector": sectors[:len(tickers)], "industry": industries[:len(tickers)]})


@pytest.fixture(scope="module")
def panel():
    return random_walk_panel(n_tickers=12, n_days=N_DAYS, seed=11)


@pytest.fixture(scope="module")
def computed(panel):
    inp = build_inputs(panel, _snapshot(list(panel)))
    return inp, *compute_alphas(inp, ALPHAS)


def test_registry_is_complete():
    names = set(ALPHAS) | set(UNAVAILABLE)
    assert names == {f"alpha{n:03d}" for n in range(1, 102)}
    assert len(ALPHAS) == 100


def test_every_alpha_computes_and_is_informative(computed):
    inp, alphas, report = computed
    assert report.ok.all(), report[~report.ok]
    for name, a in alphas.items():
        assert a.shape == inp.close.shape, name
        tail = a.iloc[-60:]
        assert tail.notna().to_numpy().mean() > 0.9, f"{name}: too many NaN"
        assert tail.nunique().max() > 1 or tail.stack().nunique() > 1, f"{name}: constant"


def test_no_alpha_looks_ahead(panel, computed):
    """Change every price and volume after day CUT: no alpha value up to CUT may move."""
    _, base, _ = computed
    rng = np.random.default_rng(0)
    shocked = {}
    for t, df in panel.items():
        df = df.copy()
        k = np.exp(rng.normal(0, 0.3, len(df) - CUT - 1))
        for col in ("open", "high", "low", "close"):
            df.iloc[CUT + 1:, df.columns.get_loc(col)] *= k
        df.iloc[CUT + 1:, df.columns.get_loc("volume")] *= rng.uniform(0.2, 5, len(df) - CUT - 1)
        shocked[t] = df
    alt, _ = compute_alphas(build_inputs(shocked, _snapshot(list(shocked))), ALPHAS)
    leaky = []
    for name in ALPHAS:
        a, b = base[name].iloc[:CUT + 1], alt[name].iloc[:CUT + 1]
        same = np.isclose(a.to_numpy(), b.to_numpy(), equal_nan=True, rtol=1e-9, atol=1e-12)
        if not same.all():
            leaky.append(name)
    assert not leaky, f"look-ahead in {leaky}"


def test_hand_checked_alphas(computed):
    inp, a, _ = computed
    pd.testing.assert_frame_equal(a["alpha101"], (inp.close - inp.open) / ((inp.high - inp.low) + .001))
    exp12 = np.sign(inp.volume.diff()) * (-inp.close.diff())
    pd.testing.assert_frame_equal(a["alpha012"], exp12, check_names=False)
    pd.testing.assert_frame_equal(a["alpha041"], np.sqrt(inp.high * inp.low) - inp.vwap)


def test_relative_volume_uses_share_units(computed):
    """alpha 7 compares adv20 with volume; in EGP units it would be constant (-1)."""
    _, a, _ = computed
    assert (a["alpha007"].iloc[-100:] != -1).to_numpy().mean() > 0.2


def test_correlation_of_constant_window_is_zero():
    idx = pd.bdate_range("2020-01-01", periods=12)
    x = pd.DataFrame({"a": np.arange(12.0), "b": np.ones(12)}, index=idx)
    y = pd.DataFrame({"a": np.arange(12.0) ** 2, "b": np.arange(12.0)}, index=idx)
    c = op.correlation(x, y, 5)
    assert c["a"].iloc[:4].isna().all() and (c["a"].iloc[4:] > 0.9).all()
    assert c["b"].iloc[:4].isna().all() and (c["b"].iloc[4:] == 0).all()
