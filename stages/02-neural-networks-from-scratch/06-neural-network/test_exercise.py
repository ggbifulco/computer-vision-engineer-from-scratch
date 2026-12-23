from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(0)
X, y = rng.normal(size=(12, 4)), rng.integers(0, 3, 12)
params = {"W1": rng.normal(size=(4, 6)), "b1": rng.normal(size=6), "W2": rng.normal(size=(6, 3)), "b2": rng.normal(size=3)}


def test_uniform_logits_cost_log_k():
    loss, _ = ex.softmax_cross_entropy(np.zeros((5, 10)), np.arange(5))
    assert loss == pytest.approx(np.log(10))


def test_huge_logits_do_not_overflow():
    loss, grad = ex.softmax_cross_entropy(np.array([[1000.0, 0.0]]), np.array([1]))
    assert loss == pytest.approx(1000)
    assert np.isfinite(grad).all()


@pytest.mark.parametrize("l2", [0.0, 0.1])
@pytest.mark.parametrize("name", ["W1", "b1", "W2", "b2"])
def test_gradients_match_finite_differences(name, l2):
    _, grads = ex.loss_and_grads(params, X, y, l2)
    assert grads[name].shape == params[name].shape
    h = 1e-6
    for i in np.ndindex(params[name].shape):
        up, down = ({k: v.copy() for k, v in params.items()} for _ in range(2))
        up[name][i] += h
        down[name][i] -= h
        numeric = (ex.loss_and_grads(up, X, y, l2)[0] - ex.loss_and_grads(down, X, y, l2)[0]) / (2 * h)
        assert grads[name][i] == pytest.approx(numeric, abs=1e-5)
