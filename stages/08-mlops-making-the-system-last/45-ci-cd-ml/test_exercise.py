from helpers import load

ex = load(__file__)

import numpy as np
import pytest

N = 10_000
rng = np.random.default_rng(0)
LIVE = (rng.random(N) < 0.8).astype(int)
SEG = np.where(np.arange(N) < 200, "tourists", "residents")
FAST = np.full(100, 20.0)


def test_a_good_model_passes():
    new = LIVE.copy()
    new[500:900] = 1
    assert ex.gate(LIVE, new, SEG, FAST, {"empty input": True}) == []
    assert ex.gate(LIVE, LIVE, SEG, FAST, {}) == []


def test_average_improves_but_a_segment_collapses():
    new = LIVE.copy()
    new[500:2500] = 1
    new[:200] = 0
    assert new.mean() > LIVE.mean()
    assert ex.gate(LIVE, new, SEG, FAST, {}) == ["segment:tourists"]


def test_overall_drop():
    new = LIVE.copy()
    new[1000:1400] = 0
    assert ex.gate(LIVE, new, SEG, FAST, {}) == ["overall"]


def test_uncertainty_counts_against_the_candidate():
    live, new = np.array([1, 1, 0, 1, 0] * 4), np.array([1, 0, 1, 1, 0] * 4)
    assert ex.accuracy_drop(live, new) > 0.1  # the means are equal, twenty rows prove nothing
    assert ex.accuracy_drop([1], [0]) == 1


def test_tail_latency_and_must_pass():
    slow = np.r_[np.full(90, 10.0), np.full(10, 500.0)]
    assert ex.gate(LIVE, LIVE, SEG, slow, {"b": False, "a": False, "c": True}) == ["latency", "must_pass:a", "must_pass:b"]


def test_tiny_segments_do_not_block():
    seg = np.array(["x"] * 3 + ["y"] * (N - 3))
    new = LIVE.copy()
    new[:3] = 0
    assert ex.gate(LIVE, new, seg, FAST, {}) == []
