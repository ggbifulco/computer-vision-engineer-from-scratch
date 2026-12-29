from helpers import load

ex = load(__file__)

import pytest


def test_speedup():
    assert ex.speedup(0.5, float("inf")) == pytest.approx(2)
    assert ex.speedup(0.1, 1000) == pytest.approx(1.111, abs=0.001)
    assert ex.speedup(1, 4) == pytest.approx(4)
    assert ex.speedup(0.8, 1) == pytest.approx(1)


SAMPLES = [["main", "clean"]] * 6 + [["main", "predict", "tanh"]] * 2 + [["main", "predict"]] + [["main"]] + [[]] * 5


def test_self_time():
    assert ex.self_time(SAMPLES) == pytest.approx({"clean": 0.6, "tanh": 0.2, "predict": 0.1, "main": 0.1})


def test_total_time():
    assert ex.total_time(SAMPLES) == pytest.approx({"main": 1, "clean": 0.6, "predict": 0.3, "tanh": 0.2})
    assert ex.total_time([["walk", "walk", "walk"], ["other"]]) == pytest.approx({"walk": 0.5, "other": 0.5})


def test_bottleneck():
    assert ex.bottleneck(1e12, 12e12, 60e12, 2e12) == (pytest.approx(6), "memory")
    assert ex.bottleneck(120e12, 1e12, 60e12, 2e12) == (pytest.approx(2), "calculations")
    assert ex.bottleneck(60e12, 2e12, 60e12, 2e12)[1] == "calculations"


def test_free_batch():
    assert ex.free_batch(8e9, 2, 60e12, 2e12) == 30
    assert ex.free_batch(8e9, 1, 60e12, 2e12) == 15  # lighter weights: faster, but fewer people for free
    assert ex.free_batch(70e9, 2, 60e12, 2e12) == 30  # the size of the model does not matter
    assert ex.free_batch(8e9, 0.5, 1e12, 2e12) == 1


def test_gpu_busy():
    assert ex.gpu_busy([], 0, 10) == 0
    assert ex.gpu_busy([(0, 2), (4, 6)], 0, 10) == pytest.approx(0.4)
    assert ex.gpu_busy([(4, 6), (0, 5), (1, 2)], 0, 10) == pytest.approx(0.6)  # overlapping, not in order
    assert ex.gpu_busy([(-5, 1), (9, 20)], 0, 10) == pytest.approx(0.2)
