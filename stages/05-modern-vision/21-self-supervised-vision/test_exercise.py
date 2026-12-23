from helpers import load

ex = load(__file__)

import copy
import pytest
import torch
from torch import nn

G = lambda: torch.Generator().manual_seed(0)
tokens = torch.randn(3, 20, 4, generator=G())


def test_mask_sizes():
    visible, mask, restore = ex.random_mask(tokens, 0.75, G())
    assert visible.shape == (3, 5, 4)
    assert mask.sum(1).tolist() == [15] * 3
    assert not torch.equal(mask[0], mask[1]), "each image needs its own mask"


def test_rebuild_puts_everything_back():
    visible, mask, restore = ex.random_mask(tokens, 0.6, G())
    token = torch.full((4,), 9.0)
    full = ex.rebuild(visible, token, restore)
    assert torch.equal(full[~mask], tokens[~mask])
    assert (full[mask] == 9).all()


def test_ema():
    student = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    teacher = copy.deepcopy(student)
    with torch.no_grad():
        student[0].weight += 1
        student[1].running_mean += 5
    old = teacher[0].weight.clone()
    ex.ema_update(teacher, student, 0.9)
    assert torch.allclose(teacher[0].weight, old + 0.1, atol=1e-6)
    assert torch.equal(teacher[1].running_mean, student[1].running_mean)


def test_knn():
    train = torch.tensor([[1.0, 0], [2, 0.1], [0, 1], [0.1, 3], [0, 5]])
    labels = torch.tensor([0, 0, 1, 1, 1])
    test = torch.tensor([[9.0, 1], [1, 9]])
    assert ex.knn_accuracy(train, labels, test, torch.tensor([0, 1]), k=2) == 1
    assert ex.knn_accuracy(train, labels, test, torch.tensor([1, 1]), k=2) == 0.5
