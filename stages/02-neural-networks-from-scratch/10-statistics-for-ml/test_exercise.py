from helpers import load

ex = load(__file__)

import numpy as np
import pytest


def test_interval_of_an_accuracy():
    right = np.array([1] * 170 + [0] * 30)
    low, high = ex.bootstrap_interval(right)
    assert low == pytest.approx(0.80, abs=0.015)
    assert high == pytest.approx(0.90, abs=0.015)


def test_interval_of_another_metric():
    times = np.random.default_rng(0).exponential(2, 400)
    low, high = ex.bootstrap_interval(times, np.median, repeats=1000)
    assert low < np.median(times) < high
    narrow = ex.bootstrap_interval(times, np.median, level=0.5, repeats=1000)
    assert low < narrow[0] < narrow[1] < high


def test_same_seed_same_result():
    values = np.arange(50)
    first = ex.bootstrap_interval(values, repeats=200, seed=3)
    assert first == ex.bootstrap_interval(values, repeats=200, seed=3)
    assert first != ex.bootstrap_interval(values, repeats=200, seed=4)


def test_no_values():
    with pytest.raises(ValueError):
        ex.bootstrap_interval([])


def test_identical_models():
    a = np.array([1, 0, 1, 1, 0])
    assert ex.paired_p_value(a, a) == pytest.approx(1)


def test_clear_difference():
    a, b = np.zeros(40), np.array([1] * 30 + [0] * 10)
    assert 0 < ex.paired_p_value(a, b) < 0.001


def test_exact_case():
    # five questions, all won by b: among the 32 possible swaps only two are as extreme
    assert ex.paired_p_value(np.zeros(5), np.ones(5), repeats=40_000) == pytest.approx(2 / 32, abs=0.006)


def test_the_sign_does_not_matter():
    rng = np.random.default_rng(2)
    a, b = rng.integers(0, 2, 60), rng.integers(0, 2, 60)
    assert ex.paired_p_value(a, b) == pytest.approx(ex.paired_p_value(b, a), abs=0.02)


def test_different_lengths():
    with pytest.raises(ValueError):
        ex.paired_p_value([1, 0], [1, 0, 1])


def test_questions_needed():
    assert ex.questions_needed(0.8, 0.05) == 246
    assert ex.questions_needed(0.5, 0.01) == 9604
    assert ex.questions_needed(0.8, 0.025) == pytest.approx(4 * ex.questions_needed(0.8, 0.05), abs=4)
