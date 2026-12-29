from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(0)
K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1.0]])
a = np.deg2rad(-5)
R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
WORLD = np.c_[rng.uniform(-1, 1, 20), rng.uniform(-1, 1, 20), rng.uniform(4, 8, 20)]


@pytest.fixture
def views():
    P1, P2 = ex.projection_matrix(K, np.eye(3), np.zeros(3)), ex.projection_matrix(K, R, np.array([-0.5, 0, 0]))
    return P1, P2, ex.project(P1, WORLD), ex.project(P2, WORLD)


def test_projection():
    P = ex.projection_matrix(K, np.eye(3), np.zeros(3))
    assert ex.project(P, np.array([[0, 0, 5.0], [1, 0, 4.0]])).tolist() == [[320, 240], [520, 240]]


def test_exact_triangulation(views):
    assert np.allclose(ex.triangulate(*views), WORLD, atol=1e-6)


def test_noise_hurts_depth_most(views):
    P1, P2, p1, p2 = views
    err = np.abs(ex.triangulate(P1, P2, p1 + rng.normal(0, .5, p1.shape), p2 + rng.normal(0, .5, p2.shape)) - WORLD).mean(0)
    assert err[2] > 3 * err[1]
    assert err[2] < 0.3


def test_wrong_matches_are_found(views):
    P1, P2, p1, p2 = views
    p2 = p2.copy()
    p2[3] += [0, 40]
    ok = ex.good_matches(P1, P2, p1, p2)
    assert not ok[3] and ok.sum() == 19


def test_points_behind_the_camera(views):
    P1, P2, *_ = views
    behind = WORLD * [1, 1, -1]
    assert not ex.good_matches(P1, P2, ex.project(P1, behind), ex.project(P2, behind)).any()
