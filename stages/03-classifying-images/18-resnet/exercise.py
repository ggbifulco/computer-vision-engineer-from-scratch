"""Fuse batch norm into the convolution

Instructions in README.md. Check your work with: python learn.py check 18
"""
import torch
from torch import nn


@torch.no_grad()
def fuse(conv, bn):
    """New nn.Conv2d (with bias) equal to bn(conv(x)) in evaluation mode. Don't modify the originals.

    bn(y) = gamma * (y - mean) / sqrt(var + eps) + beta, with running statistics. Keep stride, padding,
    dilation and groups.
    """
    raise NotImplementedError("your turn")


def fuse_all(model):
    """In every nn.Sequential inside model, replace each Conv2d immediately followed by a BatchNorm2d with
    their fusion and put nn.Identity() in place of the BatchNorm2d. Return the number of fusions."""
    raise NotImplementedError("your turn")


def stage_plan(widths, blocks, stem=64):
    """Blocks of a ResNet with basic blocks: list of dicts {"cin", "cout", "stride", "projection"}.

    The first block of each stage except the first has stride 2. A projection (1 x 1 convolution on the shortcut)
    is needed only when stride or channels change.
    """
    raise NotImplementedError("your turn")
