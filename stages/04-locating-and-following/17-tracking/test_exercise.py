from helpers import load

ex = load(__file__)

import numpy as np


def test_global_assignment_beats_greedy():
    s = np.array([[0.9, 0.8], [0.8, 0.1]])
    assert ex.match(s, 0.3) == [(0, 1), (1, 0)]
    assert ex.match(np.array([[0.9, 0.0], [0.0, 0.2]]), 0.3) == [(0, 0)]


def test_weak_detections_save_hidden_objects():
    s = np.array([[0.8, 0.0, 0.0, 0.0], [0.0, 0.7, 0.0, 0.0]])
    pairs, new = ex.two_rounds(s, [0.9, 0.3, 0.8, 0.2])
    assert pairs == [(0, 0), (1, 1)]
    assert new == [2], "a weak detection must never start a track"


def test_strong_detections_go_first():
    s = np.array([[0.5, 0.9]])
    assert ex.two_rounds(s, [0.9, 0.4]) == ([(0, 0)], [])


def test_noise_is_ignored_and_no_tracks():
    assert ex.two_rounds(np.array([[0.9]]), [0.05]) == ([], [])
    assert ex.two_rounds(np.empty((0, 2)), [0.9, 0.3]) == ([], [0])


def walk(counter, ys, i=1):
    for y in ys:
        counter.update({i: (50, y)})
    return counter.forward, counter.backward


def test_crossings_both_ways():
    c = ex.LineCounter((0, 100), (200, 100))
    assert walk(c, [80, 95, 101, 110, 130]) == (1, 0)
    assert walk(c, [120, 104, 98, 90]) == (1, 1)


def test_hesitation_counts_once():
    c = ex.LineCounter((0, 100), (200, 100))
    assert walk(c, [80, 97, 103, 98, 104, 97, 103, 120]) == (1, 0)
    assert walk(c, [80, 103, 80], i=2) == (1, 0)


def test_starting_beyond_the_line_is_not_a_crossing():
    assert walk(ex.LineCounter((0, 100), (200, 100)), [130, 140]) == (0, 0)
