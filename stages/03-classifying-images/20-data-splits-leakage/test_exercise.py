from helpers import load

ex = load(__file__)

import numpy as np
import pytest


def test_groups_stay_together():
    g = np.random.default_rng(0).integers(0, 40, 500)
    folds = ex.group_folds(g, 5)
    assert all(len(set(folds[g == name])) == 1 for name in set(g))
    assert set(folds) == set(range(5))


def test_balanced_by_rows_not_by_groups():
    g = np.array(["a"] * 6 + ["b"] * 3 + ["c"] * 2 + ["d"])
    assert np.bincount(ex.group_folds(g, 2)).tolist() == [6, 6]


def test_too_few_groups():
    with pytest.raises(ValueError):
        ex.group_folds([1, 1, 2], 3)


def test_time_windows():
    t = np.arange(1, 11)
    folds = ex.time_folds(t, horizon=0, n_folds=2, test_size=2)
    assert [t[b].tolist() for _, b in folds] == [[7, 8], [9, 10]]
    assert [t[a].max() for a, _ in folds] == [6, 8]


def test_labels_from_the_future_are_purged():
    t = np.random.default_rng(1).permutation(np.arange(1, 31))
    for train, test in ex.time_folds(t, horizon=7, n_folds=3, test_size=5):
        assert (t[train] + 7).max() <= t[test].min() - 1
        assert not set(train) & set(test)
