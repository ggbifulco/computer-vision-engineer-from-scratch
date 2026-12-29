from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(0)
Q1, Q2 = np.linalg.qr(rng.normal(size=(8, 8)))[0], np.linalg.qr(rng.normal(size=(6, 6)))[0]
TRUE = np.array([9.0, 5.0, 3.0, 1.0, 0.5, 0.1])
A = Q1[:, :6] * TRUE @ Q2.T


def test_top_component():
    u, s, v = ex.top_component(A)
    assert s == pytest.approx(9)
    assert np.allclose(A @ v, s * u)
    assert np.linalg.norm(u) == pytest.approx(1)


def test_components_match_the_svd():
    before = A.copy()
    U, S, V = ex.components(A, 3)
    assert np.allclose(S, TRUE[:3], atol=1e-6)
    assert np.allclose(U.T @ U, np.eye(3), atol=1e-6)
    best = np.linalg.norm(A - U * S @ V.T)
    assert best == pytest.approx(np.sqrt((TRUE[3:] ** 2).sum()), abs=1e-6)
    assert (A == before).all()


def test_zero_matrix():
    assert ex.top_component(np.zeros((3, 4)))[1] == 0


def test_rank_for_energy():
    assert ex.rank_for_energy([3, 4], 0.64) == 1
    assert ex.rank_for_energy([4, 3], 0.65) == 2
    assert ex.rank_for_energy(TRUE, 1.0) == 6
