from helpers import load

ex = load(__file__)

import pytest

T = [([0, 0, 10, 10], "cat"), ([100, 0, 110, 10], "dog")]


def test_all_categories():
    preds = [([0, 0, 10, 9], "cat", .9), ([0, 1, 10, 10], "cat", .8), ([100, 0, 110, 10], "cat", .7),
             ([105, 0, 115, 10], "dog", .6), ([300, 0, 310, 10], "dog", .5)]
    assert ex.diagnose(preds, T) == (["correct", "duplicate", "class", "location", "background"], 1)


def test_score_decides_who_is_the_duplicate():
    preds = [([0, 0, 10, 9], "cat", .2), ([0, 0, 10, 8], "cat", .9)]
    assert ex.diagnose(preds, T[:1]) == (["duplicate", "correct"], 0)


def test_two_close_objects_are_not_duplicates():
    truths = [([0, 0, 10, 10], "cat"), ([2, 0, 12, 10], "cat")]
    preds = [([0, 0, 10, 10], "cat", .9), ([1, 0, 11, 10], "cat", .8)]
    assert ex.diagnose(preds, truths) == (["correct", "correct"], 0)


def test_empty_images():
    assert ex.diagnose([], T) == ([], 2)
    assert ex.diagnose([([0, 0, 1, 1], "cat", .9)], []) == (["background"], 0)


def test_false_alarms_per_hour():
    frames = [["correct", "duplicate"], [], ["background"]] + [[]] * 27
    assert ex.false_alarms_per_hour(frames, fps=30) == pytest.approx(7200)
