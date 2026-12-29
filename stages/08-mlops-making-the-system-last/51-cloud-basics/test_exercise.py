from helpers import load

ex = load(__file__)

import pytest

RULES = [
    {"Effect": "Allow", "Action": ["s3:GetObject", "s3:List*"], "Resource": ["shop-docs", "shop-docs/*"]},
    {"Effect": "Deny", "Action": ["s3:*"], "Resource": ["shop-docs/drafts/*"]},
]


@pytest.mark.parametrize("action,resource,expected", [
    ("s3:GetObject", "shop-docs/returns.md", "allow"),
    ("s3:ListBucket", "shop-docs", "allow"),
    ("s3:GetObject", "shop-docs/drafts/a/b.md", "deny"),
    ("s3:DeleteObject", "shop-docs/returns.md", "default"),
    ("s3:GetObject", "shop-payroll/december.csv", "default"),
    ("s3:DeleteObject", "shop-docs/drafts/x.md", "deny"),
])
def test_decide(action, resource, expected):
    assert ex.decide(RULES, action, resource) == expected
    assert ex.decide(RULES[::-1], action, resource) == expected, "the order of the rules must not matter"


def test_decide_with_no_rules():
    assert ex.decide([], "s3:GetObject", "x") == "default"


DOORS = {"balancer": ["internet"], "api": ["balancer"], "database": ["api"], "archive": ["batch"], "batch": []}


def test_reachable():
    assert ex.reachable(DOORS, "internet") == {"balancer", "api", "database"}
    assert ex.reachable(DOORS, "api") == {"database", "balancer"}
    assert ex.reachable(DOORS, "batch") == {"archive", "balancer", "api", "database"}


def test_reachable_with_a_loop_and_a_forgotten_door():
    assert ex.reachable({"a": ["b"], "b": ["a"]}, "a") == {"b"}
    doors = {"test": ["internet"], "database": ["api", "test"], "api": []}
    assert ex.reachable(doors, "internet") == {"test", "database"}


def test_open_link():
    key = b"secret"
    s = ex.sign("anna.pdf", 1300, key)
    assert ex.open_link("anna.pdf", 1300, s, key, 1000) == "ok"
    assert ex.open_link("anna.pdf", 1300, s, key, 1300) == "expired"
    assert ex.open_link("marco.pdf", 1300, s, key, 1000) == "invalid"
    assert ex.open_link("anna.pdf", 9999, s, key, 1400) == "invalid"
    assert ex.open_link("anna.pdf", 1300, s, b"other", 1000) == "invalid"
    assert ex.open_link("marco.pdf", 1300, s, key, 5000) == "invalid", "a forged link must not reveal that it has expired"


def test_first_alarm():
    leak = [3.5] * 7 + [12] * 23
    assert ex.first_alarm(leak, 150) == 9
    assert ex.first_alarm([3.5] * 30, 150) is None
    assert ex.first_alarm([100] * 30, 150) == 5
    assert ex.first_alarm([5] * 30, 150) is None, "exactly on budget is not over"
    assert ex.first_alarm([10, 1, 1, 1], 60, days=4, wait=1) is None
    assert ex.first_alarm([20, 1, 1, 1], 60, days=4, wait=1) == 1
