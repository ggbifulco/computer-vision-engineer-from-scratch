"""A different speed for each part of the network

Instructions in README.md. Check your work with: python learn.py check 20
"""
import torch
from torch import nn


def parameter_groups(stages, lr, decay=0.5, weight_decay=0.05):
    """stages: modules from the input to the head. The last one gets lr, the one before lr * decay, then lr * decay², ...

    Return a list of {"params", "lr", "weight_decay"}: for each stage one group with weight decay for tensors with
    2+ dimensions and one with 0.0 for the others. Skip frozen parameters and empty groups.
    """
    raise NotImplementedError("your turn")


class Frozen(nn.Module):
    """Wraps a backbone so that nothing in it changes, even if someone calls .train() on the whole model."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        raise NotImplementedError("your turn")

    def train(self, mode=True):
        """Like nn.Module.train, but the backbone always stays in evaluation mode. Return self."""
        raise NotImplementedError("your turn")

    def forward(self, x):
        """Features, without building a graph"""
        raise NotImplementedError("your turn")
