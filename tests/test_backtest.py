import numpy as np
import pandas as pd
import pytest

from egxml.backtest.metrics import deflated_sharpe_ratio, max_drawdown_info, profit_factor, sharpe_ratio
from egxml.backtest.rules import backtest_signal, rule_signals
from egxml.backtest.sizing import size_from_prob
from egxml.synthetic import random_walk_panel


@pytest.fixture
def stock():
    return random_walk_panel(n_tickers=1, n_days=600, seed=3)["S00"]


def test_buy_and_hold_equals_price_ratio_minus_entry_cost(stock):
    c = 0.0015
    d, _ = backtest_signal(stock, rule_signals(stock)["buy_hold"], c)
    o = stock["open"]
    # entry cost is charged additively on the entry interval: (o2/o1 - c), then held to the last open
    expected = (o.iloc[2] / o.iloc[1] - c) * (o.iloc[-1] / o.iloc[2]) - 1
    assert (1 + d["net"]).prod() - 1 == pytest.approx(expected)


def test_no_lookahead_future_prices_do_not_change_past_pnl(stock):
    sig = rule_signals(stock)["breakout_20_10+sma200"]
    d1, _ = backtest_signal(stock, sig, 0.0015)
    shocked = stock.copy()
    shocked.iloc[400:] *= 3.0  # rewrite the future
    sig2 = rule_signals(shocked)["breakout_20_10+sma200"]
    d2, _ = backtest_signal(shocked, sig2, 0.0015)
    cut = stock.index[398]  # interval 398 uses open[399]: still untouched
    pd.testing.assert_series_equal(d1["net"].loc[:cut], d2["net"].loc[:cut])


def test_costs_charged_on_every_position_change(stock):
    sig = pd.Series(np.tile([1.0, 0.0], len(stock) // 2), index=stock.index)
    d, _ = backtest_signal(stock, sig, 0.001)
    n_changes = (d["pos"].diff().fillna(d["pos"]) != 0).sum()
    assert d["cost"].sum() == pytest.approx(n_changes * 0.001)


def test_profit_factor_and_drawdown_peak():
    assert profit_factor(pd.Series([0.02, -0.01, 0.01])) == pytest.approx(3.0)
    r = pd.Series([0.10, -0.20, 0.50, -0.05], index=pd.date_range("2024-01-01", periods=4))
    info = max_drawdown_info(r)
    assert info["trough"] == r.index[1] and info["peak"] == r.index[0]  # peak BEFORE the trough
    assert info["max_dd"] == pytest.approx(0.20)


def test_dsr_falls_as_trials_grow():
    r = pd.Series(np.random.default_rng(0).normal(0.0008, 0.01, 1500))
    assert sharpe_ratio(r) > 0
    assert deflated_sharpe_ratio(r, 1) > deflated_sharpe_ratio(r, 10) > deflated_sharpe_ratio(r, 1000)


def test_size_from_prob():
    s = size_from_prob(pd.Series([0.5, 0.7, 0.99]))
    assert s.iloc[0] == pytest.approx(0.0) and 0 < s.iloc[1] < s.iloc[2] < 1
