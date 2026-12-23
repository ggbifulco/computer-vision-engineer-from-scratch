from helpers import load

ex = load(__file__)

import threading
import time
import pytest


def test_only_the_newest_survives():
    s = ex.LatestFrame()
    for i in range(5):
        s.put(i)
    assert s.get() == 4 and s.dropped == 4
    assert s.get(timeout=0.01) is None


def test_get_waits_for_a_frame():
    s = ex.LatestFrame()
    threading.Timer(0.05, s.put, args=("late",)).start()
    assert s.get(timeout=5) == "late"


def test_close_wakes_the_reader_after_the_last_frame():
    s, out = ex.LatestFrame(), []
    s.put("last")
    s.close()
    assert s.get() == "last" and s.get() is None
    s2 = ex.LatestFrame()
    reader = threading.Thread(target=lambda: out.append(s2.get()))
    reader.start()
    time.sleep(0.02)
    s2.close()
    reader.join(timeout=2)
    assert out == [None]


def test_slow_reader_stays_fresh():
    s, delays = ex.LatestFrame(), []

    def camera():
        for i in range(60):
            s.put(time.perf_counter())
            time.sleep(0.002)
        s.close()
    threading.Thread(target=camera).start()
    while (t := s.get()) is not None:
        delays.append(time.perf_counter() - t)
        time.sleep(0.01)
    assert s.dropped > 10
    assert sorted(delays)[len(delays) // 2] < 0.03


def events(alarm, scores, dt=1.0):
    return [(i * dt, e) for i, s in enumerate(scores) if (e := alarm.update(i * dt, s))]


def test_a_spike_is_not_an_event():
    assert events(ex.Hysteresis(.7, .4, 2), [0, .9, 0, .9, .9, 0]) == []


def test_starts_and_ends_once():
    scores = [.8, .8, .8, .5, .69, .5, .3, .5, .3, .3, .3, 0]
    assert events(ex.Hysteresis(.7, .4, 2), scores) == [(2, "start"), (10, "end")]


def test_time_is_measured_not_counted():
    a = ex.Hysteresis(.7, .4, 2)
    assert a.update(0, .9) is None
    assert a.update(5, .9) == "start"
