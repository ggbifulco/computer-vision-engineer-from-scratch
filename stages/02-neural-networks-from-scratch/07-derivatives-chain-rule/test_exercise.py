from helpers import load

ex = load(__file__)

import numpy as np
import pytest


def test_numerical_gradient_on_a_known_function():
    x = np.array([[1.0, -2.0], [3.0, 0.5]])
    np.testing.assert_allclose(ex.numerical_gradient(lambda a: (a ** 2).sum(), x), 2 * x, atol=1e-8)
    np.testing.assert_allclose(ex.numerical_gradient(lambda a: a[0, 0] * a[1, 1], x), [[0.5, 0], [0, 1]], atol=1e-8)


def test_numerical_gradient_leaves_x_alone():
    x = np.array([1.0, 2.0, 3.0])
    ex.numerical_gradient(lambda a: a.sum() ** 2, x)
    np.testing.assert_array_equal(x, [1.0, 2.0, 3.0])


def test_the_student_of_the_lesson():
    dw, db = ex.neuron_gradients(np.array([0.5]), -2.0, np.array([[2.0]]), np.array([1.0]))
    assert dw[0] == pytest.approx(-0.575, abs=1e-3)
    assert db == pytest.approx(-0.287, abs=1e-3)


def test_many_inputs_and_examples():
    rng = np.random.default_rng(0)
    X, w, b, t = rng.normal(size=(20, 4)), rng.normal(size=4), 0.3, rng.integers(0, 2, 20)
    dw, db = ex.neuron_gradients(w, b, X, t)
    assert dw.shape == (4,)
    loss = lambda w, b: ex.neuron_loss(w, b, X, t)
    measured = [(loss(w + 1e-5 * e, b) - loss(w - 1e-5 * e, b)) / 2e-5 for e in np.eye(4)]
    np.testing.assert_allclose(dw, measured, atol=1e-8)
    assert db == pytest.approx((loss(w, b + 1e-5) - loss(w, b - 1e-5)) / 2e-5, abs=1e-8)


def test_a_small_step_lowers_the_loss():
    rng = np.random.default_rng(1)
    X, w, b, t = rng.normal(size=(30, 3)), rng.normal(size=3), 0.0, rng.integers(0, 2, 30)
    dw, db = ex.neuron_gradients(w, b, X, t)
    assert ex.neuron_loss(w - 0.1 * dw, b - 0.1 * db, X, t) < ex.neuron_loss(w, b, X, t)


def test_relative_error():
    assert ex.relative_error([1000.0], [1001.0]) == pytest.approx(1 / 1001)
    assert ex.relative_error([1e-9], [2e-9]) == pytest.approx(0.5)
    assert ex.relative_error([0.0, 1.0], [0.0, 1.0]) == 0
    assert ex.relative_error([1.0, 1.0], [-1.0, 1.0]) == pytest.approx(2)
