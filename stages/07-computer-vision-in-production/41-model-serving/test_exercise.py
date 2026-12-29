from helpers import load

ex = load(__file__)

import threading
import pytest

CHECKS = [(1, 0, 100), (5, 0, 100)]


@pytest.fixture
def slot():
    return ex.ModelSlot("v1", lambda x: x * 1)


def test_deploy_and_rollback(slot):
    assert slot.deploy("v2", lambda x: x * 2, CHECKS) == []
    assert slot.predict(3) == {"version": "v2", "prediction": 6}
    assert slot.rollback() == "v1"
    assert slot.predict(3) == {"version": "v1", "prediction": 3}
    with pytest.raises(RuntimeError):
        slot.rollback()


def test_bad_candidates_never_go_live(slot):
    assert len(slot.deploy("nan", lambda x: float("nan"), CHECKS)) == 2
    assert len(slot.deploy("big", lambda x: x * 50, CHECKS)) == 1
    assert len(slot.deploy("crash", lambda x: 1 / 0, CHECKS)) == 2
    assert slot.predict(3)["version"] == "v1"


def test_shadow_is_invisible(slot):
    slot.set_shadow(lambda x: x + 100)
    assert slot.predict(1) == {"version": "v1", "prediction": 1}
    slot.set_shadow(lambda x: 1 / 0)
    assert slot.predict(2)["prediction"] == 2
    assert slot.shadow_log == [(2, None)]
    slot.set_shadow(None)
    slot.predict(2)
    assert slot.shadow_log == []


def test_versions_never_mix_under_load(slot):
    wrong, stop = [], threading.Event()
    factor = {"v1": 1, "v2": 2}

    def client():
        while not stop.is_set():
            r = slot.predict(7)
            if r["prediction"] != 7 * factor[r["version"]]:
                wrong.append(r)
    threads = [threading.Thread(target=client) for _ in range(4)]
    [t.start() for t in threads]
    for _ in range(300):
        slot.deploy("v2", lambda x: x * 2, CHECKS)
        slot.rollback()
    stop.set()
    [t.join() for t in threads]
    assert wrong == []
