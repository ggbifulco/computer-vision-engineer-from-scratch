from helpers import load

ex = load(__file__)

import pytest

ALL = ["requirements.txt", "app.py"]
CARELESS = [("FROM python", [], 20), ("COPY . .", ALL, 1), ("RUN pip install", [], 90)]
CAREFUL = [("FROM python", [], 20), ("COPY requirements.txt .", ["requirements.txt"], 1),
           ("RUN pip install", [], 90), ("COPY . .", ALL, 1)]


@pytest.mark.parametrize("recipe,first,second", [(CARELESS, 111, 91), (CAREFUL, 112, 1)])
def test_build_after_a_change_in_the_code(recipe, first, second):
    files, cache = {"requirements.txt": "a", "app.py": "v1"}, set()
    assert ex.build(recipe, files, cache) == first
    assert ex.build(recipe, files, cache) == 0
    files["app.py"] = "v2"
    assert ex.build(recipe, files, cache) == second


def test_build_after_a_change_in_the_requirements():
    files, cache = {"requirements.txt": "a", "app.py": "v1"}, set()
    ex.build(CAREFUL, files, cache)
    files["requirements.txt"] = "b"
    assert ex.build(CAREFUL, files, cache) == 92


def test_deleted_secrets_are_still_there():
    layers = [{"app.py": "x"}, {".env": "KEY", "id_rsa": None}, {".env": None}]
    assert ex.leaked(layers, {".env", "id_rsa"}) == [".env"]
    assert ex.leaked([{"app.py": "x"}], {".env"}) == []


def test_gate():
    old = {i: i % 10 != 0 for i in range(100)}
    assert ex.gate(old, dict(old), {1}, 0.02) == (True, "ok")
    assert ex.gate(old, {**old, 1: False}, {1}, 0.02) == (False, "critical")
    assert ex.gate(old, {**old, 2: False, 3: False}, {1}, 0.02) == (True, "ok")
    assert ex.gate(old, {**old, 2: False, 3: False, 4: False}, {1}, 0.02) == (False, "worse")


def test_gate_does_not_forgive_missing_cases():
    old = {i: True for i in range(10)}
    assert ex.gate(old, {i: True for i in range(5)}, set(), 0.1) == (False, "worse")
    assert ex.gate(old, {i: True for i in range(1, 10)}, {0}, 0.5) == (False, "critical")


def test_gradual_release():
    users = [f"user {i}" for i in range(5000)]
    at = {s: {u for u in users if ex.gets_new_version(u, s)} for s in (0, 5, 25, 100)}
    assert not at[0] and len(at[100]) == 5000
    assert 150 < len(at[5]) < 350 and 1100 < len(at[25]) < 1400
    assert at[5] <= at[25]
    assert at[5] == {u for u in users if ex.gets_new_version(u, 5)}
