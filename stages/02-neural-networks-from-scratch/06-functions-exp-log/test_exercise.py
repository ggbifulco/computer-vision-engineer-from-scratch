from helpers import load

ex = load(__file__)

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def no_numeric_warnings():
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        yield


def test_sigmoid():
    np.testing.assert_allclose(ex.sigmoid(np.array([-2.0, 0.0, 2.0])), [0.11920292, 0.5, 0.88079708])
    np.testing.assert_allclose(ex.sigmoid(np.array([-700.0, 1000.0])), [0, 1], atol=1e-300)
    assert ex.sigmoid(np.zeros((2, 3))).shape == (2, 3)


def test_sigmoid_keeps_tiny_probabilities():
    np.testing.assert_allclose(ex.sigmoid(np.array([-50.0])), [np.exp(-50.0)], rtol=1e-9)


def test_logsumexp():
    assert ex.logsumexp(np.log([1.0, 2.0, 3.0])) == pytest.approx(np.log(6))
    assert ex.logsumexp(np.array([1000.0, 1000.0])) == pytest.approx(1000 + np.log(2))
    assert ex.logsumexp(np.array([-1000.0, -1000.0])) == pytest.approx(-1000 + np.log(2))
    assert ex.logsumexp(np.zeros((4, 3))).shape == (4,)


def test_log_softmax():
    z = np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(np.exp(ex.log_softmax(z)).sum(axis=1), 1)
    np.testing.assert_allclose(ex.log_softmax(z)[1], np.log(1 / 3))
    np.testing.assert_allclose(ex.log_softmax(np.array([0.0, 1000.0])), [-1000, 0])


def test_softmax_with_temperature():
    z = np.array([2.0, 1.0, 0.0])
    np.testing.assert_allclose(ex.softmax(z), [0.66524096, 0.24472847, 0.09003057])
    cold, hot = ex.softmax(z, 0.1), ex.softmax(z, 10.0)
    assert cold[0] > 0.999
    assert hot[0] < 0.4 and hot[0] > hot[1] > hot[2]
    np.testing.assert_allclose(ex.softmax(z + 500), ex.softmax(z))


@pytest.mark.parametrize("temperature", [0, -1.0])
def test_bad_temperature(temperature):
    with pytest.raises(ValueError):
        ex.softmax(np.array([1.0, 2.0]), temperature)
