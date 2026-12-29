from helpers import load

ex = load(__file__)

import pytest

A = {"a.png": b"one", "b.png": b"two"}


def test_fingerprint():
    f = ex.fingerprint(A)
    assert len(f) == 12 and f == ex.fingerprint(dict(reversed(A.items())))
    assert f != ex.fingerprint(A | {"b.png": b"twO"})
    assert f != ex.fingerprint({"a.png": b"one", "c.png": b"two"})
    assert ex.fingerprint({"ab": b"c"}) != ex.fingerprint({"a": b"bc"})


def test_changes():
    new = {"b.png": b"2", "c.png": b"three", "aa.png": b""}
    assert ex.changes(A, new) == {"added": ["aa.png", "c.png"], "removed": ["a.png"], "modified": ["b.png"]}
    assert ex.changes(A, dict(A)) == {"added": [], "removed": [], "modified": []}


def registry():
    r = ex.Registry()
    for files, score in ((A, 0.80), (A | {"c.png": b""}, 0.805), (A | {"d.png": b""}, 0.90), ({"d.png": b""}, 0.95)):
        r.register(files, score)
    return r


def test_gate():
    r = registry()
    assert r.champion is None
    assert r.promote(1) and r.champion == 1
    assert not r.promote(2) and r.champion == 1
    assert r.promote(3) and r.champion == 3
    assert r.promote(4, margin=0.05) and r.champion == 4  # exactly the margin is enough
    assert not r.promote(1) and r.champion == 4


def test_rollback_does_not_bounce():
    r = registry()
    with pytest.raises(ValueError):
        r.rollback()
    for n in (1, 3, 4):
        r.promote(n)
    assert r.rollback() == 3 and r.rollback() == 1 and r.champion == 1
    with pytest.raises(ValueError):
        r.rollback()
    assert r.champion == 1


def test_lineage():
    r = registry()
    assert r.versions[1]["data"] == ex.fingerprint(A)
    assert r.affected_by("a.png") == [1, 2, 3]
    assert r.affected_by("d.png") == [3, 4]
    assert r.affected_by("zzz") == []
