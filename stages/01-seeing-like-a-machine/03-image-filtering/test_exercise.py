from helpers import load

ex = load(__file__)

import numpy as np
import pytest

SQUARE = np.zeros((12, 12), bool)
SQUARE[3:9, 2:8] = True


def test_erosion_and_dilation():
    assert ex.erode(SQUARE).sum() == 16
    assert ex.dilate(SQUARE).sum() == 64
    assert ex.erode(np.ones((4, 4), bool)).sum() == 4


def test_opening_removes_specks_only():
    noisy = SQUARE.copy()
    noisy[0, 11] = noisy[11, 0] = True
    assert (ex.opening(noisy) == SQUARE).all()


def test_closing_fills_holes_even_at_the_border():
    holed = SQUARE.copy()
    holed[5, 4] = False
    assert (ex.closing(holed) == SQUARE).all()
    assert ex.closing(np.ones((5, 5), bool)).all()


def test_input_is_untouched():
    before = SQUARE.copy()
    ex.opening(SQUARE), ex.closing(SQUARE)
    assert (SQUARE == before).all()


def test_measure():
    m = ex.measure(SQUARE)
    assert m["area"] == 36 and m["box"] == (2, 3, 8, 9) and m["fill"] == 1
    assert m["centre"] == (4.5, 5.5)
    yy, xx = np.mgrid[:101, :101]
    disc = (yy - 50) ** 2 + (xx - 50) ** 2 <= 40 ** 2
    assert ex.measure(disc)["fill"] == pytest.approx(np.pi / 4, abs=0.02)
    assert ex.measure(np.zeros((3, 3), bool)) is None
