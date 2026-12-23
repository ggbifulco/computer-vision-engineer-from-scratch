from helpers import load

ex = load(__file__)

import copy
import pytest
import torch
from torch import nn


def trained(conv):
    torch.manual_seed(0)
    bn = nn.BatchNorm2d(conv.out_channels)
    nn.init.uniform_(bn.weight, 0.5, 2)
    nn.init.normal_(bn.bias)
    for _ in range(20):
        bn(conv(torch.randn(8, conv.in_channels, 12, 12) * 2 + 1))
    return conv, bn.eval()


@pytest.mark.parametrize("kw", [dict(bias=False), dict(bias=True, stride=2, padding=1), dict(groups=4, dilation=2)])
def test_same_output(kw):
    conv, bn = trained(nn.Conv2d(4, 8, 3, **kw))
    x, before = torch.randn(2, 4, 12, 12), copy.deepcopy(conv.state_dict())
    assert torch.allclose(ex.fuse(conv, bn)(x), bn(conv(x)), atol=1e-5)
    assert all(torch.equal(v, before[k]) for k, v in conv.state_dict().items())


def test_fuse_all_reaches_nested_blocks():
    a, b = trained(nn.Conv2d(3, 6, 3)), trained(nn.Conv2d(6, 6, 3, bias=False))
    model = nn.Sequential(*a, nn.ReLU(), nn.Sequential(*b, nn.ReLU()), nn.Conv2d(6, 2, 1)).eval()
    x = torch.randn(2, 3, 12, 12)
    y = model(x)
    assert ex.fuse_all(model) == 2
    assert not any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    assert torch.allclose(model(x), y, atol=1e-5)


def test_resnet18_plan():
    p = ex.stage_plan([64, 128, 256, 512], [2, 2, 2, 2])
    assert len(p) == 8
    assert [b["projection"] for b in p] == [False, False, True, False, True, False, True, False]
    assert p[2] == {"cin": 64, "cout": 128, "stride": 2, "projection": True}


def test_projection_when_only_channels_change():
    assert ex.stage_plan([256], [2])[0]["projection"] and not ex.stage_plan([256], [2])[1]["projection"]
