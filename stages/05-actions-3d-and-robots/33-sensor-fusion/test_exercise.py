from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(0)


def test_fuse():
    x, P = ex.fuse(np.array([0.0, 10]), np.diag([0.01, 4.0]), np.array([1.0, 12]), np.diag([1.0, 0.04]))
    assert np.allclose(x, [0.01 / 1.01, 10 + 2 * 4 / 4.04]) and np.allclose(np.diag(P), [0.01 / 1.01, 0.16 / 4.04])


def test_align():
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R, t = q * np.sign(np.linalg.det(q)), np.array([0.1, -0.3, 2])
    a = rng.uniform(-3, 3, (30, 3))
    r, s = ex.align(a, a @ R.T + t)
    assert np.allclose(r, R) and np.allclose(s, t)
    flat = np.c_[a[:, :2], np.zeros(30)]  # points on a plane: a mirror image would fit as well
    assert np.linalg.det(ex.align(flat, flat @ R.T + t + rng.normal(0, 0.01, (30, 3)))[0]) == pytest.approx(1)


def test_predict():
    x, P = ex.predict(np.array([1.0, 2]), np.diag([0.1, 0.2]), 4, 0.5, 0.3)
    assert np.allclose(x, [2.5, 4]) and np.allclose(P, [[0.15 + 0.015625 * 0.09, 0.1 + 0.0625 * 0.09], [0.1 + 0.0625 * 0.09, 0.2 + 0.25 * 0.09]])


def test_correct():
    x, P = np.array([0.0, 1]), np.array([[1.0, 0.5], [0.5, 1]])
    y, Q, used = ex.correct(x, P, 2.0, np.array([1.0, 0]), 1.0)
    assert used and np.allclose(y, [1, 1.5]) and Q[0, 0] == pytest.approx(0.5)
    y, Q, used = ex.correct(x, P, 25.0, np.array([1.0, 0]), 1.0)
    assert not used and np.allclose(y, x) and np.allclose(Q, P)


def test_replay_beats_using_it_now():
    dt, n = 0.1, 40
    true = [np.array([0.0, 3])]
    states, acc = [(np.array([0.5, 2.0]), np.diag([1.0, 1]))], rng.normal(0, 1, n)
    for a in acc:
        true.append(ex.predict(true[-1], np.eye(2), a, dt, 0)[0])
        states.append(ex.predict(*states[-1], a, dt, 0.01))
    H, late = np.array([1.0, 0]), 30
    x, _ = ex.replay(states, acc, dt, 0.01, late, true[late][0], H, 0.01)
    now, _, _ = ex.correct(*states[-1], true[late][0], H, 0.01)
    assert abs(x[0] - true[-1][0]) < 0.3 * abs(now[0] - true[-1][0])
    again, _ = ex.replay(states, acc, dt, 0.01, n, true[n][0], H, 0.01)  # measured right now: a normal correction
    assert np.allclose(again, ex.correct(*states[n], true[n][0], H, 0.01)[0])


def test_honest():
    e = rng.normal(0, 0.5, 20000)
    assert ex.honest(e, np.full(20000, 0.25)) == pytest.approx(0.954, abs=0.01)
    assert ex.honest(e, np.full(20000, 0.01)) < 0.4  # too sure of itself
