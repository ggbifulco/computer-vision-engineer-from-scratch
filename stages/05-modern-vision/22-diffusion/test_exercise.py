from helpers import load

ex = load(__file__)

import math
import pytest
import torch

g = lambda: torch.Generator().manual_seed(0)


def test_training_pair_on_images():
    x1, x0 = torch.randn(3, 1, 4, 4), torch.randn(3, 1, 4, 4)
    xt, v = ex.training_pair(x1, x0, torch.tensor([0.0, 0.5, 1.0]))
    assert torch.allclose(xt[0], x0[0]) and torch.allclose(xt[2], x1[2]) and torch.allclose(xt[1], (x0[1] + x1[1]) / 2)
    assert torch.allclose(xt + (1 - torch.tensor([0.0, 0.5, 1.0]).view(3, 1, 1, 1)) * v, x1, atol=1e-6)


def test_guidance():
    calls = []

    def v(x, t, cond):
        calls.append(cond)
        return torch.ones_like(x) * (0 if cond is None else cond)
    x, t = torch.zeros(2, 2), torch.zeros(2)
    assert (ex.guided(v, 3)(x, t, 2) == 6).all()
    calls.clear()
    ex.guided(v, 1)(x, t, 2)
    assert calls == [2]


def exact(x, t, cond):
    """Perfect velocity when the data is a Gaussian with mean 4 and standard deviation 0.5"""
    t = t[:, None]
    var = (1 - t) ** 2 + (0.5 * t) ** 2
    return 4 + (0.25 * t - (1 - t)) / var * (x - 4 * t)


def test_noise_becomes_data():
    x = ex.sample(exact, torch.randn(20_000, 1, generator=g()), 100)
    assert x.mean().item() == pytest.approx(4, abs=0.02)
    assert x.std().item() == pytest.approx(0.5, abs=0.02)


def test_midpoint_needs_fewer_steps():
    growth = lambda x, t, cond: x
    one = torch.ones(1, 1, dtype=torch.float64)
    error = lambda method: abs(ex.sample(growth, one, 10, method=method).item() - math.e)
    assert error("midpoint") < error("euler") / 20
