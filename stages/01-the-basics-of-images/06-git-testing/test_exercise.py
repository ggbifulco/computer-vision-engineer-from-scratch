from helpers import load

ex = load(__file__)

import math


def test_blob_id_is_the_one_of_git():
    assert ex.blob_id(b"threshold = 0.5\n") == "ef3982168bc73c1c176a7fac26915fa3ef269a97"
    assert ex.blob_id(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert ex.blob_id("perché\n".encode()) != ex.blob_id(b"perche\n")


def test_commit_name_depends_on_everything():
    a, b = ex.Repo(), ex.Repo()
    first = a.commit({"x.py": b"1", "y.py": b"2"}, "start")
    assert len(first) == 40 and a.head == first
    assert b.commit({"y.py": b"2", "x.py": b"1"}, "start") == first  # the order of the files does not matter
    names = {first, a.commit({"x.py": b"1", "y.py": b"2"}, "start")}  # same files, different parent
    for files, message in (({"x.py": b"1"}, "start"), ({"x.py": b"2", "y.py": b"1"}, "start"), ({"x.py": b"1", "y.py": b"2"}, "other")):
        names.add(ex.Repo().commit(files, message))
    assert len(names) == 5


def test_a_snapshot_does_not_change_later():
    r, files = ex.Repo(), {"x.py": b"1"}
    name = r.commit(files, "start")
    files["x.py"] = b"changed"
    assert r.commits[name]["files"] == {"x.py": b"1"}


def test_log():
    r = ex.Repo()
    assert r.log() == []
    for m in ("one", "two", "three"):
        r.commit({"x": m.encode()}, m)
    assert r.log() == ["three", "two", "one"]


def test_merge_takes_the_side_that_changed():
    base = {"a": b"1", "b": b"1", "c": b"1", "d": b"1"}
    ours = {"a": b"2", "b": b"1", "c": b"1", "d": b"1", "new": b"x"}
    theirs = {"a": b"1", "b": b"3", "d": b"1"}  # c deleted
    assert ex.merge3(base, ours, theirs) == ({"a": b"2", "b": b"3", "d": b"1", "new": b"x"}, [])


def test_merge_conflicts():
    base = {"a": b"1", "b": b"1", "c": b"1"}
    merged, conflicts = ex.merge3(base, {"a": b"2", "b": b"5", "n": b"1"}, {"a": b"3", "b": b"5", "c": b"9", "n": b"2"})
    assert conflicts == ["a", "c", "n"]  # c: deleted on one side, changed on the other
    assert merged == {"b": b"5"}  # the same change on both sides is not a conflict


def test_first_bad_halves():
    for n in (2, 3, 61, 1000):
        for bad in {1, n // 2 or 1, n - 1}:
            asked = []
            assert ex.first_bad(list(range(n)), lambda c: asked.append(c) or c < bad) == bad
            assert len(asked) <= math.ceil(math.log2(n))
