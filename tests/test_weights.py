import numpy as np
import pandas as pd
import pytest

from egxml.labeling.weights import (average_uniqueness, concurrency, indicator_matrix, panel_sample_weights,
                                    seq_bootstrap, seq_bootstrap_probs, ticker_weights, time_decay)


def test_concurrency_hand_case():
    idx = pd.date_range("2024-01-01", periods=6, freq="B")
    t0 = pd.Series(idx[[0, 2, 4]])
    t1 = pd.Series(idx[[2, 3, 5]])
    assert concurrency(idx, t0, t1).tolist() == [1, 1, 2, 1, 1, 1]


def test_afml_toy_example_first_draw_probabilities():
    """AFML section 4.5.3: events [0,2], [2,3], [4,5]; after drawing event 1 the next-draw
    probabilities are 5/14, 3/14, 6/14."""
    bars = pd.Index(range(6))
    ind = indicator_matrix(bars, pd.Series([0, 2, 4]), pd.Series([2, 3, 5]))
    assert seq_bootstrap_probs(ind, []) == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    assert seq_bootstrap_probs(ind, [1]) == pytest.approx([5 / 14, 3 / 14, 6 / 14])


def test_sequential_bootstrap_beats_standard_bootstrap_on_uniqueness():
    """The settled answer to the old 'uniqueness anomaly': on overlapping events the sequential
    bootstrap must give higher average uniqueness than the standard bootstrap."""
    rng = np.random.default_rng(0)
    bars = pd.Index(range(60))
    starts = rng.integers(0, 50, 25)
    ind = indicator_matrix(bars, pd.Series(starts), pd.Series(starts + rng.integers(2, 10, 25)))
    seq, std = [], []
    for _ in range(300):
        seq.append(average_uniqueness(ind[:, seq_bootstrap(ind, rng=rng)]).mean())
        std.append(average_uniqueness(ind[:, rng.integers(0, 25, 25)]).mean())
    # 300 runs -> standard error of each mean ~0.001, so a 0.01 gap is far beyond noise
    assert np.mean(seq) > np.mean(std) + 0.01


def test_uniqueness_and_attribution_hand_case():
    idx = pd.date_range("2024-01-01", periods=5, freq="B")
    close = pd.Series([100, 110, 121, 121, 133.1], index=idx)
    ev = pd.DataFrame({"t0": idx[[0, 1]], "t1": idx[[2, 4]]})
    w = ticker_weights(close, ev)
    # c = [1,2,2,1,1]; event 0 bars 0-2 -> mean(1, .5, .5); event 1 bars 1-4 -> mean(.5,.5,1,1)
    assert w["uniqueness"].tolist() == pytest.approx([2 / 3, 0.75])
    r = np.log(1.1)
    # event 0 earns r on bars 1 and 2 (c=2 each): r/2 + r/2; event 1 earns bars 2..4: r/2 + 0 + r
    assert w["attribution"].tolist() == pytest.approx([r, 1.5 * r])


def test_time_decay_oldest_c_newest_one():
    u = pd.Series([1.0, 1.0, 1.0, 1.0])
    t0 = pd.Series(pd.date_range("2024-01-01", periods=4))
    d = time_decay(u, t0, c=0.5)
    assert d.iloc[-1] == pytest.approx(1.0)
    assert d.is_monotonic_increasing and d.iloc[0] == pytest.approx(0.625)  # linear in cumulative uniqueness


def test_panel_weights_mean_one():
    idx = pd.date_range("2024-01-01", periods=30, freq="B")
    close = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 30))), index=idx)
    prices = {"A": pd.DataFrame({"close": close}), "B": pd.DataFrame({"close": close * 1.1})}
    ev = pd.DataFrame({"ticker": ["A", "B", "A", "B"], "t0": idx[[1, 2, 5, 9]], "t1": idx[[6, 8, 12, 15]]})
    w = panel_sample_weights(prices, ev)
    assert w["weight"].mean() == pytest.approx(1.0)
    assert (w["weight"] >= 0).all()
