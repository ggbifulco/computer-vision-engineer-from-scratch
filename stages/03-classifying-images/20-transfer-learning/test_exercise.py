from helpers import load

ex = load(__file__)

import copy
import pytest
import torch
from torch import nn


def body():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.Dropout(0.5), nn.AdaptiveAvgPool2d(1), nn.Flatten())


def test_groups():
    stages = [nn.Linear(3, 3), nn.Sequential(nn.Linear(3, 3), nn.LayerNorm(3)), nn.Linear(3, 2, bias=False)]
    g = ex.parameter_groups(stages, lr=1.0, decay=0.1)
    assert [(round(x["lr"], 6), x["weight_decay"], len(x["params"])) for x in g] == [
        (0.01, 0.05, 1), (0.01, 0.0, 1), (0.1, 0.05, 1), (0.1, 0.0, 3), (1.0, 0.05, 1)]
    torch.optim.AdamW(g)


def test_frozen_stages_are_skipped():
    a, b = nn.Linear(3, 3), nn.Linear(3, 3)
    a.requires_grad_(False)
    assert len(ex.parameter_groups([a, b], 1.0)) == 2


def test_frozen_backbone_really_does_not_change():
    model = nn.Sequential(ex.Frozen(body()), nn.Linear(4, 2))
    before = copy.deepcopy(model[0].state_dict())
    model.train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    x = torch.randn(8, 3, 8, 8) + 5
    assert torch.equal(model(x), model(x)), "dropout is still active"
    model(x).square().mean().backward()
    opt.step()
    assert all(torch.equal(v, before[k]) for k, v in model[0].state_dict().items())
    assert model[1].training and model.train() is model


def test_no_graph():
    assert not ex.Frozen(body())(torch.randn(2, 3, 8, 8)).requires_grad
