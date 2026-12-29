from helpers import load

ex = load(__file__)

import math
import pytest


def check(f, x, h=1e-6):
    v = ex.Value(x)
    f(v).backward()
    numeric = (f(ex.Value(x + h)).data - f(ex.Value(x - h)).data) / (2 * h)
    assert v.grad == pytest.approx(numeric, rel=1e-4, abs=1e-6)


@pytest.mark.parametrize("x", [0.3, 0.9, 1.7, 2.5, 4.0])
def test_each_operation(x):
    check(lambda v: v.exp(), x)
    check(lambda v: v.log(), x)
    check(lambda v: v ** 3, x)
    check(lambda v: v ** -0.5, x)


def test_a_value_used_twice_accumulates():
    check(lambda v: v.exp() * v.log() + v ** 2, 1.3)


@pytest.mark.parametrize("x", [-3.0, 0.0, 2.0])
def test_sigmoid(x):
    assert ex.sigmoid(ex.Value(x)).data == pytest.approx(1 / (1 + math.exp(-x)))
    check(ex.sigmoid, x)
