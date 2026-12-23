from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(0)


@pytest.mark.parametrize("x", [rng.normal(size=500), np.abs(rng.normal(size=500)), rng.uniform(3, 9, 500), -np.abs(rng.normal(size=500))])
def test_zero_is_exact_and_the_error_is_bounded(x):
    s, z = ex.affine_params(x)
    assert ex.dequantize(ex.quantize(np.zeros(1), s, z), s, z)[0] == 0
    q = ex.quantize(x, s, z)
    assert q.dtype == np.uint8
    assert np.abs(ex.dequantize(q, s, z) - x).max() <= s * 1.01


def test_all_zeros():
    assert ex.affine_params(np.zeros(4)) == (1.0, 0)


def test_saturates():
    s, z = ex.affine_params(np.array([0.0, 1.0]))
    assert ex.quantize(np.array([5.0, -5.0]), s, z).tolist() == [255, 0]


def test_affine_beats_symmetric_on_relu_outputs():
    x = np.maximum(rng.normal(size=5000), 0)
    s, z = ex.affine_params(x)
    sym = np.abs(x).max() / 127
    err = lambda y: np.square(y - x).mean()
    assert err(ex.dequantize(ex.quantize(x, s, z), s, z)) < err(np.round(x / sym) * sym) / 2


def test_integer_matmul():
    A, B = rng.normal(size=(40, 64)), np.abs(rng.normal(size=(64, 20)))
    (sa, za), (sb, zb) = ex.affine_params(A), ex.affine_params(B)
    out = ex.int_matmul(ex.quantize(A, sa, za), sa, za, ex.quantize(B, sb, zb), sb, zb)
    assert np.abs(out - A @ B).max() < 0.5
