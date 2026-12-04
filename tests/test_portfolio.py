"""Phase B4: bet sizing and the event-to-portfolio backtest."""
import numpy as np
import pandas as pd

from egxml.backtest.portfolio import (active_average, bet_sizes, equal_weight, execution_returns,
                                      run_portfolio, strategy_table, target_weights)
from egxml.synthetic import random_walk_panel


def test_bet_sizes():
    p = [0.3, 0.5, 0.6, 0.9, np.nan]
    assert bet_sizes(p, "all").tolist() == [1, 1, 1, 1, 1]
    assert bet_sizes(p, "filter").tolist() == [0, 0, 1, 1, 0]
    s = bet_sizes(p, "size", step=0.1)
    assert s[0] == 0 and s[1] == 0 and s[4] == 0 and 0 < s[2] < s[3] <= 1
    assert np.allclose(s * 10, np.round(s * 10))


def test_active_average_counts_only_open_accepted_bets():
    cal = pd.bdate_range("2021-01-04", periods=10)
    bets = pd.DataFrame({"ticker": ["A", "A", "A", "B"], "t0": cal[[1, 3, 2, 0]], "t1": cal[[5, 6, 8, 2]],
                         "size": [0.4, 0.8, 0.0, 1.0]})
    a = active_average(bets, cal, ["A", "B"])
    assert np.allclose(a["A"], [0, 0.4, 0.4, 0.6, 0.6, 0.8, 0, 0, 0, 0])
    assert np.allclose(a["B"], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    w = target_weights(pd.DataFrame({"A": [1.0, 1.0], "B": [1.0, 0.0]}), max_positions=1)
    assert w.sum(axis=1).tolist() == [1.0, 1.0] and w["A"].tolist() == [0.5, 1.0]
    w2 = target_weights(pd.DataFrame({"A": [1.0], "B": [1.0]}), max_positions=20)
    assert np.isclose(w2.sum(axis=1).iloc[0], 0.1)


def test_portfolio_trades_next_open_charges_costs_and_never_looks_ahead():
    p = random_walk_panel(n_tickers=5, n_days=300, seed=2)
    cal = p["S00"].index
    R = execution_returns(p, cal)
    rng = np.random.default_rng(0)
    W = pd.DataFrame(rng.uniform(0, 0.2, (len(cal), 5)), index=cal, columns=list(p))
    d = run_portfolio(W, R, cost_per_side=0.0015)
    # position over day k is the weight decided at day k-1
    k = 50
    assert np.isclose(d["gross"].iloc[k], (W.iloc[k - 1] * R.iloc[k]).sum())
    assert np.isclose(d["cost"].sum(), 0.0015 * (W.shift(1).fillna(0).diff().abs().iloc[1:-1].sum().sum()
                                                  + W.shift(1).fillna(0).iloc[0].abs().sum()))
    # changing prices after day 200 leaves P&L up to day 198 unchanged
    p2 = {t: df.copy() for t, df in p.items()}
    for df in p2.values():
        df.iloc[201:, :4] *= 1.7
    d2 = run_portfolio(W, execution_returns(p2, cal), 0.0015)
    pd.testing.assert_series_equal(d["net"].iloc[:199], d2["net"].iloc[:199])
    ew = equal_weight(pd.DataFrame(True, index=cal, columns=list(p)))
    assert np.allclose(ew.sum(axis=1), 1.0)
    tab = strategy_table({"ew": run_portfolio(ew, R, 0.0015)})
    assert {"Sharpe", "DSR", "max_DD", "exposure", "turnover_yr"} <= set(tab.columns)


def test_limit_day_entries():
    from egxml.backtest.portfolio import limit_day_entries
    cal = pd.bdate_range("2021-01-04", periods=5)
    px = {"A": pd.DataFrame({"close": [10, 12.1, 12.2, 9.7, 9.8]}, index=cal)}
    b = pd.DataFrame({"ticker": ["A", "A", "A"], "t0": cal[[1, 2, 3]]})
    assert limit_day_entries(b, px).tolist() == [True, False, True]


def test_positions_wait_for_a_trading_day():
    from egxml.backtest.portfolio import actual_positions
    cal = pd.bdate_range("2021-01-04", periods=6)
    W = pd.DataFrame({"A": [0.0, 0.5, 0.5, 0.0, 0.0, 0.0]}, index=cal)
    R = pd.DataFrame({"A": 0.0}, index=cal)
    trad = pd.DataFrame({"A": [True, True, False, True, False, True]}, index=cal)
    pos = actual_positions(W, R, trad)["A"].tolist()
    # entry wanted for day 2, but day 2 has no trading -> enters day 3;
    # exit wanted for day 4, no trading -> exits day 5
    assert pos == [0.0, 0.0, 0.0, 0.5, 0.5, 0.0]
