from helpers import load

ex = load(__file__)

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def no_numeric_warnings():
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        yield


def test_entropy():
    assert ex.entropy([0.5, 0.5]) == pytest.approx(1)
    assert ex.entropy([0.9, 0.1]) == pytest.approx(0.4690, abs=1e-4)
    assert ex.entropy([1.0, 0.0]) == pytest.approx(0)
    assert ex.entropy(np.ones(8) / 8) == pytest.approx(3)


def test_kl_divergence():
    p = [0.5, 0.25, 0.125, 0.125]
    assert ex.kl_divergence(p, p) == pytest.approx(0)
    assert ex.kl_divergence(p, [0.25] * 4) == pytest.approx(0.25)
    assert ex.kl_divergence([0.9, 0.1], [0.5, 0.5]) != pytest.approx(ex.kl_divergence([0.5, 0.5], [0.9, 0.1]))


def test_kl_with_zeros():
    assert ex.kl_divergence([1.0, 0.0], [0.5, 0.5]) == pytest.approx(1)
    assert ex.kl_divergence([1.0, 0.0], [1.0, 0.0]) == pytest.approx(0)
    assert ex.kl_divergence([0.5, 0.5], [1.0, 0.0]) == float("inf")


def test_cross_entropy():
    logits = np.array([[4.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 6.0, 0.0]])
    assert ex.cross_entropy(logits[1:2], np.array([2])) == pytest.approx(np.log(3))
    assert ex.cross_entropy(logits, np.array([0, 1, 0])) == pytest.approx(2.38, abs=0.01)


def test_cross_entropy_with_huge_logits():
    logits = np.array([[1000.0, 0.0], [0.0, 1000.0]])
    assert ex.cross_entropy(logits, np.array([0, 1])) == pytest.approx(0)
    assert ex.cross_entropy(logits, np.array([1, 0])) == pytest.approx(1000)


def test_label_smoothing_punishes_overconfidence():
    target = np.array([0])
    sure, calm = np.array([[30.0, 0.0, 0.0]]), np.array([[3.0, 0.0, 0.0]])
    assert ex.cross_entropy(sure, target) < ex.cross_entropy(calm, target)
    assert ex.cross_entropy(sure, target, 0.1) > ex.cross_entropy(calm, target, 0.1)
    q = np.exp([3.0, 0, 0]) / np.exp([3.0, 0, 0]).sum()
    expected = -(np.array([0.9 + 0.1 / 3, 0.1 / 3, 0.1 / 3]) * np.log(q)).sum()
    assert ex.cross_entropy(calm, target, 0.1) == pytest.approx(expected)


def test_perplexity():
    assert ex.perplexity([0.1, 0.1, 0.1]) == pytest.approx(10)
    assert ex.perplexity([1.0, 1.0]) == pytest.approx(1)
    assert ex.perplexity([0.5, 0.125]) == pytest.approx(4)
    assert np.isfinite(ex.perplexity(np.full(5000, 0.01)))
