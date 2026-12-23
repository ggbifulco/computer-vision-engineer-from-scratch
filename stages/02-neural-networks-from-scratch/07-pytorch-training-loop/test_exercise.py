from helpers import load

ex = load(__file__)

import math
import pytest
import torch
from torch import nn


def test_schedule():
    lr = [ex.learning_rate(s, 1.0, 10, 110, floor=0.1) for s in range(130)]
    assert lr[0] == pytest.approx(0.1) and lr[9] == pytest.approx(1) and lr[10] == pytest.approx(1)
    assert lr[60] == pytest.approx(0.55)
    assert lr[110] == pytest.approx(0.1) and lr[129] == pytest.approx(0.1)


def test_early_stopping():
    s = ex.EarlyStopping(2, min_delta=0.01)
    assert [s.update(v) for v in (1.0, 0.995, 0.9, math.nan, 0.95)] == [(True, False), (False, False), (True, False), (False, False), (False, True)]


def test_resuming_gives_the_same_curve(tmp_path):
    def fresh():
        torch.manual_seed(0)
        m = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Dropout(0.3), nn.Linear(16, 1))
        return m, torch.optim.AdamW(m.parameters(), lr=0.01)

    def train(m, o, steps):
        out = []
        for _ in range(steps):
            x = torch.randn(8, 4)
            loss = (m(x) - x.sum(1, keepdim=True)).square().mean()
            o.zero_grad(); loss.backward(); o.step()
            out.append(loss.item())
        return out

    whole = train(*fresh(), 20)
    m, o = fresh()
    first = train(m, o, 10)
    ex.save(tmp_path / "ck.pt", m, o, 10)
    torch.manual_seed(999)
    m, o = fresh()
    train(m, o, 3)
    assert ex.load(tmp_path / "ck.pt", m, o) == 10
    assert first + train(m, o, 10) == pytest.approx(whole)
