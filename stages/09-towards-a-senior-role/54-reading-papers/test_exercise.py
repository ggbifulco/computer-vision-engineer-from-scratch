from helpers import load

ex = load(__file__)

import numpy as np
import pytest


def test_mixup():
    x, t = np.arange(12.0).reshape(4, 3), np.eye(4)
    r = np.random.default_rng(0)
    lam, other = r.beta(0.5, 0.5), r.permutation(4)
    mx, mt = ex.mixup(x, t, 0.5, np.random.default_rng(0))
    assert np.allclose(mx, lam * x + (1 - lam) * x[other]) and np.allclose(mt.sum(1), 1)
    assert np.allclose(mt @ x, mx)  # images and answers were blended in the same way


def test_paired():
    rng = np.random.default_rng(0)
    hard = rng.normal(0, 5, 12)  # some seeds are harder for both
    mean, low, high = ex.paired(70 + hard, 71 + hard + rng.normal(0, 0.3, 12), rng)
    assert low < mean < high and low > 0.5 and high < 1.5


def test_verdict():
    assert [ex.verdict(*r) for r in ((0.1, 2), (-2, -0.1), (-0.1, 2.7))] == ["better", "worse", "no evidence"]


def test_fair_choice():
    val = {5: [0.88, 0.89], 60: [0.67, 0.70], 10: [0.87, 0.86]}
    test = {5: [0.87, 0.89], 60: [0.68, 0.66], 10: [0.95, 0.97]}  # 10 looks better, but only on the test
    k, score = ex.fair_choice(val, test)
    assert k == 5 and score == pytest.approx(0.88)


def test_lucky_gain():
    rng = np.random.default_rng(0)
    assert ex.lucky_gain(1, 0.015, rng) == pytest.approx(0, abs=0.001)
    assert ex.lucky_gain(20, 0.015, rng) == pytest.approx(0.028, abs=0.001)


def test_ablation():
    def run(on):
        return 70 + 5 * ("images" in on) + 1 * ("answers" in on) - 2 * ("schedule" in on)

    got = ex.ablation(run, ["answers", "schedule", "images"])
    assert got == {"images": 5, "answers": 1, "schedule": -2} and list(got) == ["images", "answers", "schedule"]
