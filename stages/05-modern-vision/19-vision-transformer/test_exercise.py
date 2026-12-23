from helpers import load

ex = load(__file__)

import pytest
import torch

x = torch.randn(2, 3, 8, 12, generator=torch.Generator().manual_seed(0))


def test_patches_in_reading_order():
    t = ex.patchify(x, 4)
    assert t.shape == (2, 6, 48)
    assert torch.equal(t[0, 1], x[0, :, 0:4, 4:8].flatten())
    assert torch.equal(t[1, 3], x[1, :, 4:8, 0:4].flatten())


def test_round_trip():
    assert torch.equal(ex.unpatchify(ex.patchify(x, 4), 4, 8, 12), x)
    assert torch.equal(ex.unpatchify(ex.patchify(x, 2), 2, 8, 12), x)


def test_wrong_size():
    with pytest.raises(ValueError):
        ex.patchify(x, 5)


def test_same_grid_is_untouched():
    pos = torch.randn(1, 17, 8)
    assert ex.resize_positions(pos, (4, 4)) is pos


def test_rectangular_grid_and_class_token():
    pos = torch.randn(1, 17, 8)
    out = ex.resize_positions(pos, (6, 10))
    assert out.shape == (1, 61, 8)
    assert torch.equal(out[:, 0], pos[:, 0])
    assert ex.resize_positions(pos[:, 1:], (6, 10), class_token=False).shape == (1, 60, 8)


def test_axes_are_not_swapped():
    rows = torch.arange(4.0).repeat_interleave(4).reshape(1, 16, 1)  # the value is the row number
    out = ex.resize_positions(rows, (8, 4), class_token=False).reshape(8, 4)
    assert torch.allclose(out[:, 0], out[:, 3], atol=1e-5)
    assert (out[1:, 0] > out[:-1, 0]).all()
