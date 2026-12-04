import numpy as np
import pandas as pd

from egxml.validation.splitters import PanelPurgedKFold, WalkForward, leakage_report, split_holdout


def _random_events(n=800, n_tickers=15, seed=0):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2015-01-01", "2023-12-29")
    pos0 = np.sort(rng.integers(0, len(cal) - 30, n))
    pos1 = pos0 + rng.integers(1, 25, n)
    ev = pd.DataFrame({"ticker": rng.choice([f"S{i}" for i in range(n_tickers)], n),
                       "t0": cal[pos0], "t1": cal[pos1]})
    return ev.sort_values(["t0", "ticker"]).reset_index(drop=True), cal


def test_kfold_tests_every_event_once_and_never_leaks():
    ev, cal = _random_events()
    cv = PanelPurgedKFold(n_splits=5, embargo_days=10, calendar=cal)
    seen = []
    for train, test in cv.split(ev):
        rep = leakage_report(ev, train, test, embargo_days=10, calendar=cal)
        assert rep["n_overlapping"] == 0 and rep["shared_rows"] == 0
        assert rep["n_train"] > 0
        seen.append(test)
    allt = np.concatenate(seen)
    assert len(allt) == len(ev) and len(np.unique(allt)) == len(ev)


def test_kfold_keeps_same_day_events_in_one_block():
    ev, cal = _random_events()
    for _, test in PanelPurgedKFold(n_splits=5, calendar=cal).split(ev):
        test_days = set(ev["t0"].iloc[test])
        others = ev.drop(index=ev.index[test])
        assert not test_days & set(others["t0"])


def test_kfold_purges_events_spanning_the_test_window():
    # one long event that starts before and ends inside the 2nd block must not train it
    ev, cal = _random_events()
    folds = list(PanelPurgedKFold(n_splits=4, embargo_days=0, calendar=cal).split(ev))
    train, test = folds[1]
    start = ev["t0"].iloc[test].min()
    spanning = ev.index[(ev["t0"] < start) & (ev["t1"] >= start)]
    assert len(spanning) > 0
    assert not set(spanning) & set(train)


def test_walk_forward_trains_only_on_the_past():
    ev, _ = _random_events()
    for train, test in WalkForward(first_test_year=2018).split(ev):
        assert ev["t1"].iloc[train].max() < ev["t0"].iloc[test].min()


def test_holdout_split_has_no_straddlers():
    ev, _ = _random_events()
    dev, hold = split_holdout(ev, "2022-01-01")
    assert ev["t1"].iloc[dev].max() < pd.Timestamp("2022-01-01")
    assert ev["t0"].iloc[hold].min() >= pd.Timestamp("2022-01-01")
    assert not set(dev) & set(hold)


def test_cpcv_split_counts_paths_and_no_leakage():
    from math import comb
    from egxml.validation.splitters import PanelCombinatorialPurgedCV
    ev, cal = _random_events()
    cv = PanelCombinatorialPurgedCV(n_groups=6, n_test_groups=2, embargo_days=10, calendar=cal)
    splits = list(cv.split(ev))
    assert len(splits) == comb(6, 2)
    times_tested = np.zeros(len(ev), int)
    g = cv.groups(ev)
    for train, test in splits:
        times_tested[test] += 1
        assert not set(train) & set(test)
        for k in np.unique(g[test]):                       # no leakage against each test block
            blk = np.flatnonzero(g == k)
            assert leakage_report(ev, train, blk, embargo_days=10, calendar=cal)["n_overlapping"] == 0
    assert (times_tested == comb(5, 1)).all()
    paths = cv.paths(ev)
    assert len(paths) == comb(5, 1)
    for p in paths:                                          # each path covers every group exactly once
        assert sorted(k for _, k in p) == list(range(6))
