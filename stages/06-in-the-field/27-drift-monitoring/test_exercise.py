from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(0)


def test_ks():
    assert ex.ks([1, 2, 3], [1, 2, 3]) == 0
    assert ex.ks([1, 2], [5, 6]) == 1
    assert ex.ks([1, 2, 3, 4], [3, 4, 5, 6]) == 0.5
    assert ex.ks([1, 1, 2], [1, 2, 2]) == pytest.approx(1 / 3)


def test_threshold_grows_with_the_number_of_tests():
    assert ex.ks_threshold(100, 100, 1) == pytest.approx(0.192, abs=1e-3)
    assert ex.ks_threshold(100, 100, 200) > ex.ks_threshold(100, 100, 1)


REF = {f"f{i}": rng.normal(size=1000) for i in range(100)}
normal_day = lambda: {k: rng.normal(size=300) for k in REF}


def test_quiet_when_nothing_happens():
    m = ex.Monitor(REF)
    assert [m.check(normal_day()) for _ in range(10)] == [[]] * 10


def test_one_alert_per_episode():
    m, out = ex.Monitor(REF, days=3), []
    for _ in range(6):
        day = normal_day()
        day["f7"] = rng.normal(1.0, 1, 300)
        out.append(m.check(day))
    assert out == [[], [], ["f7"], [], [], []]


def test_a_single_bad_day_is_forgiven():
    m, out = ex.Monitor(REF, days=2), []
    for shift in (1, 0, 1, 1):
        day = normal_day()
        day["f7"] = rng.normal(shift, 1, 300)
        out.append(m.check(day))
    assert out == [[], [], [], ["f7"]]


def test_tiny_but_significant_drift_is_ignored():
    m = ex.Monitor({"x": rng.normal(size=200_000)}, days=1)
    assert m.check({"x": rng.normal(0.05, 1, 200_000)}) == []
