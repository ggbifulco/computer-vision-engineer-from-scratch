from helpers import load

ex = load(__file__)

import numpy as np
import pytest

BOX = [[10, 20, 50, 100]]


def test_known_conversions():
    assert ex.convert(BOX, "xyxy", "xywh").tolist() == [[10, 20, 40, 80]]
    assert np.allclose(ex.convert(BOX, "xyxy", "cxcywhn", (100, 200)), [[.3, .3, .4, .4]])


@pytest.mark.parametrize("a", ["xyxy", "xywh", "cxcywhn"])
@pytest.mark.parametrize("b", ["xyxy", "xywh", "cxcywhn"])
def test_round_trips(a, b):
    start = ex.convert(BOX, "xyxy", a, (100, 200))
    assert np.allclose(ex.convert(ex.convert(start, a, b, (100, 200)), b, a, (100, 200)), start)


def test_size_is_required_and_empty_is_fine():
    with pytest.raises(ValueError):
        ex.convert(BOX, "xyxy", "cxcywhn")
    assert ex.convert([], "xywh", "xyxy").shape == (0, 4)


def test_giou():
    a = np.array([[0, 0, 10, 10.0]] * 3)
    b = np.array([[0, 0, 10, 10], [20, 0, 30, 10], [90, 0, 100, 10.0]])
    same, near, far = ex.giou(a, b)
    assert same == 1
    assert near == pytest.approx(-1 / 3) and far < near


def test_nms_keeps_different_classes():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    scores = np.array([.8, .9, .7, .1])
    assert ex.nms(boxes, scores, ["person"] * 4, .5) == [1, 3]
    assert ex.nms(boxes, scores, ["person", "person", "dog", "dog"], .5) == [1, 2, 3]
    assert ex.nms(np.empty((0, 4)), [], [], .5) == []
