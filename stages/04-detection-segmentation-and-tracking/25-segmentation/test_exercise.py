from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(0)


def test_starts():
    assert ex.starts(10, 4, 1) == [0, 3, 6]
    assert ex.starts(11, 4, 1) == [0, 3, 6, 7]
    assert ex.starts(3, 4, 1) == [0] and ex.starts(4, 4, 1) == [0]


@pytest.mark.parametrize("shape", [(50, 70), (16, 16), (5, 40), (17, 16)])
def test_pixelwise_model_gives_the_exact_result(shape):
    img, seen = rng.random(shape), []

    def predict(t):
        seen.append(t.shape)
        return t * 2
    assert np.allclose(ex.predict_tiled(img, predict, 16, 4), img * 2)
    assert set(seen) == {(16, 16)}


def test_unreliable_borders_are_damped():
    def shaky(t):  # correct in the middle, wrong on its edge
        out = np.ones_like(t)
        out[[0, -1]] = out[:, [0, -1]] = 0
        return out
    inner = ex.predict_tiled(np.zeros((40, 40)), shaky, 16, 8)[8:-8, 8:-8]
    assert inner.min() > 0.75


def test_dice():
    a, empty = np.zeros((4, 4)), np.zeros((4, 4))
    a[:2] = 1
    half = np.zeros((4, 4))
    half[0] = 1
    assert ex.mean_dice([a], [a]) == 1
    assert ex.mean_dice([half], [a]) == pytest.approx(2 / 3)
    assert ex.mean_dice([empty, a], [empty, empty]) == 0.5
