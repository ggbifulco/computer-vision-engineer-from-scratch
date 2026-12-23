from helpers import load

ex = load(__file__)

import pytest
import torch
from torch import nn


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 8, 3, 2), nn.BatchNorm2d(8), nn.ReLU(), nn.Dropout(0.5), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 4))
    model.train()
    path = tmp_path_factory.mktemp("onnx") / "m.onnx"
    ex.export(model, torch.randn(2, 3, 32, 32), path)
    return model, path


def test_same_numbers_for_any_batch(exported):
    model, path = exported
    assert not model.training
    assert ex.worst_gap(model, path, [torch.randn(n, 3, 32, 32) for n in (1, 2, 7)]) < 1e-4


def test_a_different_model_is_noticed(exported):
    model, path = exported
    x = [torch.randn(1, 3, 32, 32)]
    with torch.no_grad():
        model[-1].bias[2] += 0.5
    assert ex.worst_gap(model, path, x) == pytest.approx(0.5, abs=1e-3)
    with torch.no_grad():
        model[-1].bias[2] -= 0.5


def test_bottleneck():
    r = ex.bottleneck({"decode": [900, 90, 50, 50, 50], "model": [500, 8, 10, 10, 200], "nms": [1, 1, 20, 20, 20]})
    assert r["stage"] == "decode"
    assert r["share"] == pytest.approx(50 / 80)
    assert r["fps"] == pytest.approx(12.5) and r["fps_parallel"] == pytest.approx(20)
