from helpers import load

ex = load(__file__)

import numpy as np
import pytest


def test_exact_p_values():
    assert ex.sign_flip_p([1, 1, 1]) == 0.25
    assert ex.sign_flip_p([1, -1]) == 1
    assert ex.sign_flip_p([0.1] * 8) == 2 / 256


def test_pairing_reveals_small_consistent_gains():
    rng = np.random.default_rng(0)
    base = rng.normal(0.8, 0.05, 8)  # splits differ far more than models
    a = dict(enumerate(base))
    b = {k: v + 0.01 + rng.normal(0, 0.002) for k, v in a.items()}
    r = ex.compare(a, b)
    assert r["verdict"] == "better" and r["splits"] == 8
    assert r["delta"] == pytest.approx(0.01, abs=0.002)
    assert ex.compare(b, a)["verdict"] == "worse"


def test_noise_is_indistinguishable():
    assert ex.compare({0: .8, 1: .7, 2: .9}, {0: .81, 1: .69, 2: .91})["verdict"] == "indistinguishable"


def test_only_shared_splits():
    assert ex.compare({0: 1, 1: 1, 2: 1}, {1: 1, 2: 1, 3: 99})["splits"] == 2
    with pytest.raises(ValueError):
        ex.compare({0: 1}, {0: 1})


def test_flatten():
    assert ex.flatten({"model": {"depth": 3, "reg": {"l2": 1}}, "lr": 0.1, "extra": {}}) == {"model.depth": 3, "model.reg.l2": 1, "lr": 0.1, "extra": {}}
