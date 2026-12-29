from helpers import load

ex = load(__file__)

import math

import numpy as np
import pytest


def test_angle():
    assert ex.angle((0, 0), (0, 3), (3, 3)) == pytest.approx(90)
    assert ex.angle((0, 0), (1, 1), (2, 2)) == pytest.approx(180)
    assert ex.angle((5, 0), (0, 0), (3, 0)) == pytest.approx(0)


def test_uncertain_points_give_nan():
    leg = np.array([[0, 0], [0, 3], [3, 3]])
    out = ex.knee_angles(np.stack([leg, leg, leg]), [[0.9, 0.9, 0.9], [0.9, 0.9, 0.1], [0.3, 0.9, 0.9]])
    assert out[0] == pytest.approx(90) and math.isnan(out[1]) and out[2] == pytest.approx(90)


def test_joint_order_is_a_parameter():
    p = np.array([[[3, 3], [9, 9], [0, 0], [0, 3]]])
    assert ex.knee_angles(p, [[1, 0, 1, 1]], hip=2, knee=3, ankle=0)[0] == pytest.approx(90)


def test_reps():
    assert ex.count_reps([170, 90, 170, 80, 160]) == 2
    assert ex.count_reps([170, 105, 170]) == 0
    assert ex.count_reps([170, 99, 101, 98, 102, 170]) == 1  # trembling near the threshold
    assert ex.count_reps([170, 90]) == 0


def test_nan_does_not_break_a_repetition():
    nan = float("nan")
    assert ex.count_reps([170, 90, nan, nan, 120, 170]) == 1
    assert ex.count_reps([nan, nan]) == 0


def test_oks():
    truth, k = np.zeros((3, 2)), np.array([0.05, 0.1, 0.1])
    assert ex.oks(truth, truth, [1, 1, 1], 100, k) == 1
    moved = truth.copy()
    moved[0] = [100, 100]
    assert ex.oks(moved, truth, [0, 1, 1], 100, k) == 1
    assert ex.oks(moved, truth, [1, 1, 1], 100, k) == pytest.approx(2 / 3)
    one = truth + [1, 0]
    assert ex.oks(one, truth, [0, 1, 0], 100, k) == pytest.approx(math.exp(-0.5))
    assert math.isnan(ex.oks(truth, truth, [0, 0, 0], 100, k))
