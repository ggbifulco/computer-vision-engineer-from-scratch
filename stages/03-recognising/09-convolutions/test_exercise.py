from helpers import load

ex = load(__file__)

import numpy as np
import pytest
import torch
from torch.nn import functional as F

rng = np.random.default_rng(0)


def test_max_pool_by_hand():
    x = np.arange(16.0).reshape(1, 4, 4)
    assert ex.max_pool(x, 2, 2).tolist() == [[[5, 7], [13, 15]]]
    assert ex.max_pool(-x, 2, 2).tolist() == [[[0, -2], [-8, -10]]]


@pytest.mark.parametrize("k, stride", [(2, 2), (3, 2), (3, 1)])
def test_max_pool_like_pytorch(k, stride):
    x = rng.normal(size=(3, 11, 8))
    assert np.allclose(ex.max_pool(x, k, stride), F.max_pool2d(torch.tensor(x), k, stride).numpy())


@pytest.mark.parametrize("k, stride", [(2, 2), (3, 2), (4, 1)])
def test_conv_transpose_like_pytorch(k, stride):
    x, w = rng.normal(size=(3, 5, 4)), rng.normal(size=(3, 6, k, k))
    theirs = F.conv_transpose2d(torch.tensor(x)[None], torch.tensor(w), stride=stride)[0].numpy()
    assert np.allclose(ex.conv_transpose(x, w, stride), theirs)


def test_checkerboard_comes_from_uneven_overlap():
    even, uneven = (ex.conv_transpose(np.ones((1, 6, 6)), np.ones((1, 1, k, k)), 2)[0, 3:-3, 3:-3] for k in (4, 3))
    assert np.ptp(even) == 0 and np.ptp(uneven) > 0


def test_cost():
    assert ex.cost(64, 128, 3, 56, 56) == (73728, 73728 * 56 * 56)
    full, light = ex.cost(64, 128, 3, 56, 56)[1], ex.cost(64, 128, 3, 56, 56, separable=True)[1]
    assert 8 < full / light < 9
