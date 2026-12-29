"""Three instruments for a network that does not learn

Instructions in README.md. Check your work with: python learn.py check 16
"""
import torch
from torch import nn


@torch.no_grad()
def dead_units(model, x):
    """For every nn.ReLU, by name: the share of units (last dimension) that output zero for the whole batch.

    Use forward hooks and remove them all, even if the forward pass fails.
    """
    raise NotImplementedError("your turn")


def update_ratios(model, lr):
    """After backward: name -> lr * |grad| / |weight| for parameters with 2+ dimensions and a gradient.
    About 1e-3 is healthy."""
    raise NotImplementedError("your turn")


def disconnected(model, loss):
    """Sorted names of trainable parameters that do not influence loss (no gradient, or exactly zero everywhere).
    Must leave every .grad as it was."""
    raise NotImplementedError("your turn")
