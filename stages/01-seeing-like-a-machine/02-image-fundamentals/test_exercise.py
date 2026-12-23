from helpers import load

ex = load(__file__)

import numpy as np
import pytest


def test_same_size_is_identity():
    img = np.random.default_rng(0).random((5, 7, 3))
    assert np.allclose(ex.resize_bilinear(img, 5, 7), img)


def test_known_values():
    assert np.allclose(ex.resize_bilinear(np.array([[0, 10]]), 1, 4), [[0, 2.5, 7.5, 10]])
    assert np.allclose(ex.resize_bilinear(np.array([[0, 2, 4, 6]]), 1, 2), [[1, 5]])


def test_agrees_with_pytorch():
    torch = pytest.importorskip("torch")
    img = np.random.default_rng(1).random((13, 9))
    theirs = torch.nn.functional.interpolate(torch.tensor(img)[None, None], size=(20, 31), mode="bilinear", align_corners=False)
    assert np.allclose(ex.resize_bilinear(img, 20, 31), theirs[0, 0].numpy())


def test_letterbox():
    assert ex.letterbox_params(480, 640, 320) == (0.5, 0, 40)
    assert ex.letterbox_params(640, 480, 320) == (0.5, 40, 0)


def test_round_trip_and_clipping():
    box = np.array([[100, 50, 300, 200]])
    s, left, top = ex.letterbox_params(480, 640, 320)
    assert np.allclose(ex.boxes_to_original(box * s + [left, top, left, top], 480, 640, 320), box)
    assert ex.boxes_to_original([[0, 0, 320, 320]], 480, 640, 320).tolist() == [[0, 0, 640, 480]]
