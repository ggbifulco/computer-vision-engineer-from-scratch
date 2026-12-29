from helpers import load

ex = load(__file__)

import pytest


def load(n):
    return list(range(n))


def double(rows, factor=2):
    return [r * factor for r in rows]


def total(rows):
    return sum(rows)


def broken(rows):
    raise RuntimeError("disk full")


def build(store, n=4, factor=2, last=total):
    p = ex.Pipeline(store)
    p.add("load", load, n=n)
    p.add("double", double, needs=["load"], factor=factor)
    p.add("total", last, needs=["double"])
    return p


def test_second_run_does_nothing(tmp_path):
    a, b = build(tmp_path), build(tmp_path)
    assert a.run("total") == b.run("total") == 12
    assert a.executed == ["load", "double", "total"] and b.executed == []


def test_only_downstream_steps_rerun(tmp_path):
    build(tmp_path).run("total")
    p = build(tmp_path, factor=3)
    assert p.run("total") == 18 and p.executed == ["double", "total"]
    p = build(tmp_path, last=len_of)
    assert p.run("total") == 4 and p.executed == ["total"]


def len_of(rows):
    return len(rows)


def test_failures_leave_no_trace(tmp_path):
    p = build(tmp_path, last=broken)
    for _ in range(2):
        with pytest.raises(RuntimeError):
            p.run("total")
    assert len(list(tmp_path.iterdir())) == 2


def test_cycles(tmp_path):
    p = ex.Pipeline(tmp_path)
    p.add("a", total, needs=["b"])
    p.add("b", total, needs=["a"])
    with pytest.raises(ValueError):
        p.run("a")


def test_parameter_order_is_irrelevant():
    assert ex.fingerprint(load, {"a": 1, "b": 2}, []) == ex.fingerprint(load, {"b": 2, "a": 1}, [])
    assert ex.fingerprint(load, {}, ["x", "y"]) != ex.fingerprint(load, {}, ["y", "x"])
