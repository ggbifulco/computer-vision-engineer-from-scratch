from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(0)


def test_coreset_covers_the_rare_cases():
    x = np.r_[rng.normal(0, 0.01, (500, 3)), [[5, 0, 0]], [[0, 9, 0]]]
    assert ex.coreset(x, 3) == [0, 501, 500]
    assert ex.coreset(x, 1) == [0]
    assert len(set(ex.coreset(rng.normal(0, 1, (50, 4)), 20))) == 20


def test_map():
    memory = np.array([[0.0, 0.0], [10.0, 0.0]])
    patches = np.array([[[0, 0], [3, 4]], [[10, 1], [6, 0]]])
    assert np.allclose(ex.anomaly_map(patches, memory), [[0, 5], [1, 4]])


def test_threshold():
    s = rng.permutation(200).astype(float)
    limit = ex.choose_threshold(s, 0.01)
    assert limit == 197 and (s > limit).sum() == 2
    assert (s > ex.choose_threshold(s, 0)).sum() == 0
    assert (s > ex.choose_threshold(s, 0.05)).sum() == 10


def test_threshold_keeps_its_promise_on_new_pieces():
    limit = ex.choose_threshold(rng.gamma(4, 1, 5000), 0.02)
    assert (rng.gamma(4, 1, 5000) > limit).mean() == pytest.approx(0.02, abs=0.01)


def test_stopped():
    total, share = ex.stopped(5000, 0.005, 0.9, 0.02)
    assert total == pytest.approx(122) and share == pytest.approx(22.5 / 122)
    assert ex.stopped(1000, 0, 0.9, 0) == (0, 0)
