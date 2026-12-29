from helpers import load

ex = load(__file__)

import pytest


def test_scales_to_pixels():
    boxes, bad = ex.parse_boxes("Found:\n- fire extinguisher: [100, 200, 300, 400]\n- door: [0,0,1000,1000]", 2000, 500)
    assert boxes == [("fire extinguisher", (200, 100, 600, 200)), ("door", (0, 0, 2000, 500))]
    assert bad == 0


def test_rejects_impossible_boxes():
    text = "a: [0, 0, 1200, 10] b: [50, 50, 50, 90] c: [90, 10, 20, 30] d: [-5, 0, 10, 10] ok: [1.5, 2, 3, 4]"
    boxes, bad = ex.parse_boxes(text, 1000, 1000)
    assert [b[0] for b in boxes] == ["ok"] and bad == 4
    assert ex.parse_boxes("I see nothing.", 10, 10) == ([], 0)


@pytest.mark.parametrize("text, value", [("Yes, there is.", True), ("NO.", False), ("I know nothing", None), ("Well... no, yes is wrong", False), ("", None)])
def test_yes_no(text, value):
    assert ex.yes_no(text) is value


def test_a_model_that_always_says_yes():
    r = ex.paired_report([("Yes", "Yes")] * 10)
    assert r == {"recall": 1, "hallucination": 1, "paired": 0}


def test_mixed():
    r = ex.paired_report([("yes", "no"), ("no", "no"), ("yes", "yes"), ("maybe", "hard to say")])
    assert r == {"recall": .5, "hallucination": .25, "paired": .25}
