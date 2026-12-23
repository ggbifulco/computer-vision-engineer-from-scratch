from helpers import load

ex = load(__file__)

import numpy as np
import pytest


def content(img, box):
    x1, y1, x2, y2 = np.asarray(box).astype(int)
    return img[y1:y2, x1:x2]


@pytest.mark.parametrize("times", [0, 1, 2, 3, 4, 5])
def test_boxes_follow_right_angles(times):
    img = np.zeros((20, 30))
    img[5:9, 10:25] = 1
    out, boxes = ex.rotate90(img, [[10, 5, 25, 9]], times)
    assert content(out, boxes[0]).all() and content(out, boxes[0]).sum() == img.sum()


def test_free_rotation_agrees_with_right_angles():
    square = [[10, 5, 25, 9]]
    _, exact = ex.rotate90(np.zeros((30, 30)), square, 1)
    assert np.allclose(ex.rotate_boxes(square, 90, (15, 15)), exact)


def test_enclosing_box_grows():
    b = ex.rotate_boxes([[-1, -1, 1, 1]], 45, (0, 0))[0]
    assert np.allclose(b, [-2 ** .5, -2 ** .5, 2 ** .5, 2 ** .5])


A, B, LA, LB = np.zeros((10, 10)), np.ones((10, 10)), np.array([1.0, 0]), np.array([0, 1.0])


def test_cutmix_label_is_the_pasted_area():
    for centre in [(5, 5), (0, 0), (9, 3)]:
        img, label = ex.cutmix(A, LA, B, LB, 0.36, centre)
        assert label[1] == pytest.approx(img.mean())
        assert label.sum() == pytest.approx(1)
    assert ex.cutmix(A, LA, B, LB, 0.36, (5, 5))[1][1] == pytest.approx(0.36)
    assert ex.cutmix(A, LA, B, LB, 0.36, (0, 0))[1][1] < 0.36
    assert A.sum() == 0
