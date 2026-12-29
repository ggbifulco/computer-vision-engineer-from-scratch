from helpers import load

ex = load(__file__)

import pytest


def test_budget_left():
    assert ex.budget_left(1_000_000, 1_000_000, 0.999) == 1
    assert ex.budget_left(999_500, 1_000_000, 0.999) == pytest.approx(0.5)
    assert ex.budget_left(998_000, 1_000_000, 0.999) == pytest.approx(-1)
    assert ex.budget_left(0, 0, 0.999) == 1


def test_burn_rate():
    assert ex.burn_rate(1, 1000, 0.999) == pytest.approx(1)
    assert ex.burn_rate(144, 10_000, 0.999) == pytest.approx(14.4)
    assert ex.burn_rate(0, 0, 0.999) == 0


def test_page_only_for_serious_and_present_problems():
    quiet, bad = (0, 1000), (100, 1000)
    assert not ex.should_page([], 0.999)
    assert not ex.should_page([quiet] * 60, 0.999)
    assert not ex.should_page([quiet] * 59 + [bad], 0.999)  # one bad minute: the long window is calm
    assert ex.should_page([quiet] * 40 + [bad] * 20, 0.999)
    assert not ex.should_page([quiet] * 30 + [bad] * 20 + [quiet] * 10, 0.999)  # already over
    assert ex.should_page([quiet] * 500 + [bad] * 20, 0.999)  # what happened hours ago does not matter


def test_windows_weigh_requests_not_minutes():
    # a night minute with 1 request out of 1 failed must not count like a full minute
    assert not ex.should_page([(0, 10_000)] * 55 + [(0, 10_000)] * 4 + [(1, 1)], 0.999)


def test_percentile():
    t = list(range(100, 0, -1))
    assert (ex.percentile(t, 0.5), ex.percentile(t, 0.99), ex.percentile(t, 1)) == (50, 99, 100)
    assert ex.percentile([3], 0.01) == 3
    assert ex.percentile([1, 1, 1, 9], 0.75) == 1 and ex.percentile([1, 1, 1, 9], 0.76) == 9
    assert t[0] == 100  # the list given is not changed


def test_availability():
    assert ex.availability([0.99, 0.99]) == pytest.approx(0.9801)
    assert ex.availability([[0.99, 0.99]]) == pytest.approx(0.9999)
    assert ex.availability([0.999, [0.9, 0.9, 0.9], 0.5]) == pytest.approx(0.999 * 0.999 * 0.5)
    assert ex.availability([]) == 1


def test_retry_budget():
    b = ex.RetryBudget(share=0.1, most=2)
    assert not b.allow_retry()
    for _ in range(10):
        b.request()
    assert b.allow_retry() and not b.allow_retry()
    for _ in range(1000):
        b.request()
    assert [b.allow_retry() for _ in range(4)] == [True, True, False, False]
