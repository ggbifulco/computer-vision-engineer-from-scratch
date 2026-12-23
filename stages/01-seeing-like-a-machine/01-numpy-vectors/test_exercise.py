from helpers import load

ex = load(__file__)

import tracemalloc
import numpy as np

rng = np.random.default_rng(0)


def test_matches_the_definition():
    A, B = rng.normal(size=(7, 3)), rng.normal(size=(5, 3))
    expected = [[np.linalg.norm(a - b) for b in B] for a in A]
    assert np.allclose(ex.pairwise_distances(A, B), expected)


def test_identical_points_give_zero_not_nan():
    A = rng.normal(size=(200, 40)) * 1e3
    D = ex.pairwise_distances(A, A)
    assert not np.isnan(D).any()
    assert np.allclose(np.diag(D), 0, atol=1e-2)


def test_memory_stays_two_dimensional():
    A, B = rng.normal(size=(600, 128)), rng.normal(size=(600, 128))
    tracemalloc.start()
    ex.pairwise_distances(A, B)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 60e6, "a (600, 600, 128) array alone would take 370 MB"


def test_nearest_is_sorted_and_correct():
    A, B = rng.normal(size=(20, 4)), rng.normal(size=(50, 4))
    full = ex.pairwise_distances(A, B).argsort(1)
    assert (ex.nearest(A, B, 5) == full[:, :5]).all()
    assert ex.nearest(A, B[:3], 3).shape == (20, 3)
