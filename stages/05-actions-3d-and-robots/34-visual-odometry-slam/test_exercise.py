from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(0)
c, s = np.cos(-0.1), np.sin(-0.1)
R, t = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), np.array([-0.9, 0.1, -0.3])
P = rng.uniform((-6, -5, 3), (6, 5, 15), (200, 3))
Q = P @ R.T + t
A, B = P[:, :2] / P[:, 2:], Q[:, :2] / Q[:, 2:]


def true_e():
    x, y, z = t / np.linalg.norm(t)
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]) @ R


def test_essential():
    E = ex.essential(A[:20], B[:20])
    assert np.allclose(np.linalg.svd(E)[1], [1, 1, 0], atol=1e-8)
    assert min(np.abs(E - true_e()).max(), np.abs(E + true_e()).max()) < 1e-6


def test_triangulate():
    for i in range(5):
        assert np.allclose(ex.triangulate(A[i], B[i], R, t), P[i])


def test_ransac():
    b = B + rng.normal(0, 0.0003, B.shape)
    b[:60] = rng.uniform(-0.6, 0.6, (60, 2))
    E, ok = ex.ransac(A, b, 0.002, 400, np.random.default_rng(1))
    assert ok[60:].mean() > 0.6 and ok[:60].sum() <= 3
    assert min(np.abs(E - true_e()).max(), np.abs(E + true_e()).max()) < 0.03


def test_poses():
    assert np.allclose(ex.compose(np.array([1, 2, np.pi / 2]), np.array([3, 1, 0.5])), [0, 5, np.pi / 2 + 0.5])
    p, q = np.array([1.0, -2, 3.0]), np.array([4.0, 0.5, -3.0])
    m = ex.relative(p, q)
    assert np.allclose(ex.compose(p, m), q) and m[2] == pytest.approx(2 * np.pi - 6)


def test_close_loop():
    path = np.array([[0.0, 0], [1, 0], [2, 0], [3, 0], [4, 4]])
    out = ex.close_loop(path, (0, 0))
    assert np.allclose(out[0], 0) and np.allclose(out[-1], 0) and np.allclose(out[2], [0, -2])


def test_ate():
    a = rng.normal(size=(50, 2))
    turn = np.array([[c, -s], [s, c]])
    assert ex.ate(a @ turn.T + [5, -3], a) == pytest.approx(0, abs=1e-9)
    assert ex.ate(a * [1, -1], a) > 0.5  # a mirror image is not the same path
    assert ex.ate(a * 2, a) == pytest.approx(np.sqrt(((a - a.mean(0)) ** 2).sum(1).mean()))
