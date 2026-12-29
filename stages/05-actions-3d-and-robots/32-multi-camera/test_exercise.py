from helpers import load

ex = load(__file__)

import numpy as np

rng = np.random.default_rng(0)


def test_make_batches():
    assert ex.make_batches([0, 1, 2, 3, 40, 100], 3, 30) == [(2, 3), (33, 1), (70, 1), (130, 1)]
    assert ex.make_batches([0, 30], 4, 30) == [(30, 2)]


def test_to_floor():
    H = np.array([[0.01, 0, -3], [0, 0.02, 1], [0, 0.001, 1]])
    got = ex.to_floor(H, np.array([[100.0, 50, 300, 500], [0, 0, 40, 0]]))
    assert np.allclose(got, [[-1 / 1.5, 11 / 1.5], [-2.8, 1]])


def test_clock_shift():
    t = np.arange(200) * 0.2
    walk = np.c_[8 * np.cos(t / 6), 5 * np.sin(t / 4)]
    a = walk[10:150] + rng.normal(0, 0.05, (140, 2))
    assert ex.clock_shift(a, walk[14:154], 8) == -4
    assert ex.clock_shift(a, walk[7:120], 8) == 3


def test_fuse():
    p = np.array([[0, 0], [0.3, 0], [0.4, 0], [5, 5], [5.2, 5], [9, 9.0]])
    got = ex.fuse(p, ["A", "B", "A", "A", "C", "B"], 1.0)
    assert sorted(map(sorted, got)) == [[0], [1, 2], [3, 4], [5]]  # 0 and 2 come from the same camera


def test_handover():
    good = {"both": 0, "look": 0}
    for _ in range(20):
        left = np.sort(rng.uniform(0, 240, 25))
        look, order = rng.normal(size=(25, 16)), rng.permutation(25)
        a, b = look + rng.normal(0, 1.6, look.shape), (look + rng.normal(0, 1.6, look.shape))[order]
        into = (left + rng.normal(31, 4, 25))[order]
        m = ex.handover(left, a, into, b, 31, 4, 1.6)
        good["both"] += sum(order[j] == i for i, j in m.items()) / 500
        m = ex.handover(left, a, into, b, 31, 1e6, 1.6)
        good["look"] += sum(order[j] == i for i, j in m.items()) / 500
    assert good["both"] > 0.7 > 0.5 > good["look"]
    assert ex.handover(np.array([10.0]), np.zeros((1, 2)), np.array([5.0]), np.zeros((1, 2)), 30, 5, 1) == {}


def test_moved_cameras():
    assert ex.moved_cameras({("A", "B"): 0.15, ("A", "C"): 0.14, ("B", "C"): 0.16}) == []
    assert ex.moved_cameras({("A", "B"): 1.3, ("A", "C"): 0.14, ("B", "C"): 1.5}) == ["B"]
