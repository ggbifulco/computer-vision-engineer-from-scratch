from helpers import load

ex = load(__file__)

import numpy as np
import pytest

Y = np.array([1, 1, 0, 1, 0, 0])
S = np.array([.9, .8, .7, .6, .5, .4])


def test_known_points():
    assert ex.recall_at_precision(Y, S, 1.0) == (pytest.approx(2 / 3), .8)
    assert ex.recall_at_precision(Y, S, 0.75) == (1.0, .6)


def test_order_of_rows_is_irrelevant():
    p = np.random.default_rng(0).permutation(6)
    assert ex.recall_at_precision(Y[p], S[p], 0.75) == (1.0, .6)


def test_ties_cannot_be_split():
    assert ex.recall_at_precision(np.array([1, 0, 0]), np.array([.5, .5, .5]), 0.9) == (0.0, None)


def test_unreachable_target():
    assert ex.recall_at_precision(np.array([0, 1]), np.array([.9, .1]), 0.9) == (0.0, None)


accuracy = lambda y, s: float(((s >= .5) == y).mean())


def test_interval_shrinks_with_more_data():
    rng = np.random.default_rng(0)

    def width(n):
        y = rng.integers(0, 2, n)
        s = np.clip(y * .4 + rng.random(n) * .6, 0, 1)
        low, high = ex.bootstrap_interval(accuracy, y, s, n=300)
        assert low <= accuracy(y, s) <= high
        return high - low
    assert width(2000) < width(50) / 3


def test_reproducible_and_safe_with_rare_classes():
    y = np.array([1] + [0] * 5)
    one_class = lambda y, s: 1.0 if 0 < y.sum() < len(y) else pytest.fail("single class resample")
    assert ex.bootstrap_interval(one_class, y, y.astype(float), n=100) == (1.0, 1.0)
