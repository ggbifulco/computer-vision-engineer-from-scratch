from helpers import load

ex = load(__file__)

import pytest


def test_windows():
    assert ex.windows(32, 16, 8) == [0, 8, 16]
    assert ex.windows(30, 16, 8) == [0, 8, 14]
    assert ex.windows(16, 16, 4) == [0] and ex.windows(5, 16, 4) == [0]


def test_events_are_joined():
    starts = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40]
    scores = [0, .9, .9, 0, 0, 0, 0, 0, 0, .7, 0]
    assert ex.events(starts, scores, 16) == [(4, 24), (36, 52)]
    assert ex.events(starts, scores, 16, least=2) == [(4, 24)]
    assert ex.events(starts, scores, 16, limit=0.95) == []


def test_a_hole_inside_an_action_does_not_split_it():
    assert ex.events([0, 4, 8, 12], [.9, .1, .9, .9], 8) == [(0, 20)]
    assert ex.events([0, 8, 16], [.9, .9, .9], 8) == [(0, 24)]
    assert ex.events([0, 10], [.9, .9], 8) == [(0, 8), (10, 18)]


def test_iou():
    assert ex.iou((40, 60), (50, 80)) == pytest.approx(0.25)
    assert ex.iou((0, 10), (0, 10)) == 1
    assert ex.iou((0, 10), (20, 30)) == 0


def test_score():
    true = [(0, 10), (50, 60)]
    assert ex.score_events([(1, 11), (100, 110)], true) == (1, 1, 1)
    assert ex.score_events([(0, 10), (1, 10)], true) == (1, 1, 1)  # the same event is not worth two points
    assert ex.score_events([], true) == (0, 0, 2)
    assert ex.score_events([(0, 5)], []) == (0, 1, 0)
