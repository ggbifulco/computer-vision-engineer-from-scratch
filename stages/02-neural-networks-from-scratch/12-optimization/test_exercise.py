from helpers import load

ex = load(__file__)

import numpy as np
import pytest


def test_sgd_without_momentum():
    p = np.array([4.0])
    optimizer = ex.SGD([p], lr=0.1)
    for expected in (3.2, 2.56, 2.048):
        optimizer.step([2 * p])
        assert p[0] == pytest.approx(expected)


def test_momentum_reaches_ten_times_the_speed():
    p = np.array([0.0])
    optimizer = ex.SGD([p], lr=0.01, momentum=0.9)
    for _ in range(300):
        before = p[0]
        optimizer.step([np.array([1.0])])
    assert before - p[0] == pytest.approx(0.1, rel=1e-6)


def test_first_adam_step_is_as_long_as_the_learning_rate():
    a, b = np.array([1.0, 1.0]), np.array([[1.0]])
    ex.AdamW([a, b], lr=0.01).step([np.array([1e-3, -500.0]), np.array([[7.0]])])
    np.testing.assert_allclose(a, [0.99, 1.01], atol=1e-6)
    np.testing.assert_allclose(b, [[0.99]], atol=1e-6)


def test_adam_matches_known_values():
    p = np.array([1.0])
    optimizer = ex.AdamW([p], lr=0.1)
    optimizer.step([np.array([1.0])])
    optimizer.step([np.array([-0.5])])
    m, v = (0.09 - 0.05) / 0.19, (0.000999 + 0.00025) / 0.001999
    assert p[0] == pytest.approx(0.9 - 0.1 * m / np.sqrt(v), abs=1e-6)


def test_weight_decay_acts_without_a_gradient():
    p = np.array([2.0])
    ex.AdamW([p], lr=0.1, weight_decay=0.5).step([np.array([0.0])])
    assert p[0] == pytest.approx(2.0 * (1 - 0.05))


def test_adam_goes_down_a_narrow_valley():
    p, curvature = np.array([-4.0, 1.0]), np.array([1.0, 1000.0])
    optimizer = ex.AdamW([p], lr=0.05)
    for _ in range(800):
        optimizer.step([curvature * p])
    assert np.abs(p).max() < 0.05


def test_schedule():
    f = lambda s: ex.cosine_schedule(s, total=1000, warmup=100, peak=1.0, final=0.1)
    assert f(0) == 0 and f(50) == pytest.approx(0.5) and f(100) == pytest.approx(1)
    assert f(550) == pytest.approx(0.55)
    assert f(1000) == pytest.approx(0.1) and f(5000) == pytest.approx(0.1)
    values = [f(s) for s in range(100, 1001)]
    assert values == sorted(values, reverse=True)
    assert ex.cosine_schedule(0, 100, 0, 1.0) == pytest.approx(1)


def test_clipping_uses_one_norm_for_everything():
    grads = [np.array([3.0, 0.0]), np.array([[4.0]])]
    clipped, norm = ex.clip_gradients(grads, 1.0)
    assert norm == pytest.approx(5)
    np.testing.assert_allclose(clipped[0], [0.6, 0])
    np.testing.assert_allclose(clipped[1], [[0.8]])
    np.testing.assert_array_equal(grads[0], [3.0, 0.0])


def test_small_gradients_are_left_alone():
    clipped, _ = ex.clip_gradients([np.array([0.3, 0.4]), np.zeros(2)], 1.0)
    np.testing.assert_allclose(clipped[0], [0.3, 0.4])
    clipped, norm = ex.clip_gradients([np.zeros(3)], 1.0)
    assert norm == 0 and not np.isnan(clipped[0]).any()
