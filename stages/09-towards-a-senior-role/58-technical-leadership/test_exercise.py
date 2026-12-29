from helpers import load

ex = load(__file__)

import pytest

OPTIONS = {"api": {"quality": 4, "data": 2}, "own": {"quality": 3, "data": 5}, "product": {"quality": 2, "data": 4}}


def test_choose_ranks():
    r = ex.choose(OPTIONS, {"quality": 3, "data": 1})
    assert [n for n, _ in r] == ["api", "own", "product"]  # 3.5, 3.5: alphabetical order; then 2.5
    assert r[2][1] == pytest.approx(2.5)
    assert ex.choose(OPTIONS, {"quality": 1, "data": 1})[0] == ("own", pytest.approx(4))


def test_constraints_come_before_scores():
    r = ex.choose(OPTIONS, {"quality": 100, "data": 1}, {"data": 4})
    assert [n for n, _ in r] == ["own", "product"]
    assert ex.choose(OPTIONS, {"quality": 1}, {"quality": 5}) == []


def test_break_even():
    assert ex.break_even([100, 10, 10, 10], [40, 40, 40, 40]) == 4  # 130 against 160; at month 3 it is a tie
    assert ex.break_even([100, 10], [40, 40]) is None
    assert ex.break_even([1], [2]) == 1


def test_worth_trying():
    assert not ex.worth_trying(0.6, 8, 10, 0.85)
    assert ex.worth_trying(0.6, 120, 10, 0.85)  # 28 against 48
    assert not ex.worth_trying(0.95, 120, 10, 0.85)  # we already know more than the trial can tell


def test_waiting_days():
    assert ex.waiting_days(16, 80, 240) == pytest.approx(48)
    assert ex.waiting_days(4, 80, 240) == pytest.approx(12)


def test_at_risk():
    history = {"a": ["Ada"] * 9 + ["Bruno"], "b": ["Ada", "Bruno"], "c": ["Elio"] * 4, "d": ["Elio", "Carla"], "e": list("ABCDE")}
    assert ex.at_risk(history, {"Ada", "Bruno", "Carla", "A", "B"}) == {"a": "Ada", "c": None, "d": "Carla"}
    assert ex.at_risk(history, {"Ada", "Bruno", "Carla", "A", "B"}, share=0.1).get("a", "safe") == "safe"


def test_review_order():
    c = [("optional", "rename"), ("question", "why a copy?"), ("blocking", "crashes when empty"), ("question", "tests?")]
    assert [t for _, t in ex.review_order(c)] == ["crashes when empty", "why a copy?", "tests?", "rename"]
