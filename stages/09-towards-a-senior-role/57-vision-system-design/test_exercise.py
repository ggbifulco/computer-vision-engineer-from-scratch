from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(0)


def test_camera():
    n, seconds = ex.camera(120, 0.4, 1500)
    assert n == 1200 and seconds == pytest.approx(0.1 / 1500)
    assert ex.camera(100, 0.7, 1000, 3)[0] == 429  # rounded up


def test_late_share():
    assert ex.late_share([0.05, 0.1, 0.19, 0.25], 300, 1500) == 0.25


def test_cheapest():
    good, bad = np.array([1.0, 2, 3, 4]), np.array([3.5, 5, 6, 7])
    t, cost = ex.cheapest(good, bad, 0.5, 1, 1)
    assert 3 < t <= 5 and cost == pytest.approx(0.125)
    t, cost = ex.cheapest(good, bad, 0.5, 1, 100)
    assert t == 3.5 and cost == pytest.approx(0.125)  # selling a bad one is terrible: lose a good one
    t, cost = ex.cheapest(np.array([1.0, 9]), np.array([5.0]), 1e-6, 1, 10)
    assert t == np.inf and cost == pytest.approx(1e-5)  # so rare that doing nothing is cheaper


def test_evidence():
    assert ex.evidence(0.01) == 299 and ex.evidence(0.1) == 29
    assert ex.evidence(0.01, 0.99) == 459


def test_tiles():
    assert ex.tiles(640, 640, 640, 64) == 1 and ex.tiles(300, 200, 640, 64) == 1
    assert ex.tiles(1216, 640, 640, 64) == 2 and ex.tiles(1217, 640, 640, 64) == 3
    assert ex.tiles(8192, 5464, 640, 64) == 15 * 10


def test_keep():
    s = rng.uniform(0, 1, 50_000)
    m = ex.keep(s, 0.9, 0.05, 0.02, np.random.default_rng(1))
    assert m[s >= 0.9].all() and m[s > 0.8501].all()
    assert m[s < 0.85].mean() == pytest.approx(0.02, abs=0.004)
