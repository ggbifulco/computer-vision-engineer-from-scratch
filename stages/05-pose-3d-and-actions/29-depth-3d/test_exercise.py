from helpers import load

ex = load(__file__)

import numpy as np
import pytest

F, H, W = 200, 60, 80


def table(tilt=0.0, box=0.12, noise=0.0, seed=0):
    """Depth in mm of a (tilted) table 1 m away, with a box whose top is parallel to it"""
    v, u = np.mgrid[:H, :W]
    n = np.array([np.sin(tilt), 0, np.cos(tilt)])
    ray = np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones((H, W))], -1) @ n
    z = 1.0 / ray
    top = (1.0 - box) / ray
    z[20:40, 30:55] = top[20:40, 30:55]
    return 1000 * (z + np.random.default_rng(seed).normal(0, noise, z.shape))


def test_to_depth():
    out = ex.to_depth([[20, 10], [0, -1]], 300, 0.1)
    assert np.allclose(out[0], [1.5, 3.0]) and np.isnan(out[1]).all()


def test_to_points():
    d = np.zeros((2, 3))
    d[1, 2] = 2000
    assert np.allclose(ex.to_points(d, 100, 1, 0), [[0.02, 0.02, 2.0]])
    d[:] = 1000
    assert ex.to_points(d, 100, 1, 0).shape == (6, 3)


def test_plane_with_many_intruders():
    rng = np.random.default_rng(1)
    floor = np.c_[rng.uniform(-1, 1, (600, 2)), np.zeros(600)]
    p = np.r_[floor, rng.uniform(0.1, 1, (400, 3))]
    n, a, on = ex.find_plane(p)
    assert np.linalg.norm(n) == pytest.approx(1) and abs(n[2]) == pytest.approx(1, abs=1e-3)
    assert on[:600].all() and on[600:].sum() < 10


def test_points_in_a_row_are_skipped():
    line = np.c_[np.arange(50.0), np.zeros((50, 2))]
    p = np.r_[line, [[0, 1, 0], [1, 2, 0], [3, 1, 0]]]
    n, _, on = ex.find_plane(p)
    assert np.isfinite(n).all() and on.all()


@pytest.mark.parametrize("tilt", [0, 0.3])
def test_height(tilt):
    assert ex.box_height(table(tilt), F, W / 2, H / 2) == pytest.approx(0.12, abs=0.002)


def test_height_with_noise_and_holes():
    d = table(0.2, 0.08, noise=0.001)
    d[::7, ::5] = 0
    d[25, 36] = 300  # a wrong pixel, very close to the camera
    assert ex.box_height(d, F, W / 2, H / 2) == pytest.approx(0.08, abs=0.004)
