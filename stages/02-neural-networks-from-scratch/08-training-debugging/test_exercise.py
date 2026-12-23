from helpers import load

ex = load(__file__)

import pytest
import torch
from torch import nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.act, self.b, self.forgotten = nn.Linear(4, 10), nn.ReLU(), nn.Linear(10, 1), nn.Linear(4, 4)

    def forward(self, x):
        return self.b(self.act(self.a(x)))


@pytest.fixture
def net():
    torch.manual_seed(0)
    return Net()


x = torch.randn(64, 4, generator=torch.Generator().manual_seed(1))


def test_dead_units(net):
    with torch.no_grad():
        net.a.bias[:3] = -1000
    assert ex.dead_units(net, x)["act"] == pytest.approx(0.3)


def test_hooks_are_removed(net):
    ex.dead_units(net, x)
    with pytest.raises(Exception):
        ex.dead_units(net, torch.randn(2, 99))
    assert not net.act._forward_hooks


def test_update_ratios(net):
    net(x).square().mean().backward()
    r = ex.update_ratios(net, 0.1)
    assert set(r) == {"a.weight", "b.weight"}
    assert r["b.weight"] == pytest.approx((0.1 * net.b.weight.grad.norm() / net.b.weight.norm()).item(), rel=1e-4)


def test_disconnected(net):
    assert ex.disconnected(net, net(x).mean()) == ["forgotten.bias", "forgotten.weight"]
    assert all(p.grad is None for p in net.parameters())
    cut = net.b(net.act(net.a(x)).detach()).mean()
    assert "a.weight" in ex.disconnected(net, cut)
