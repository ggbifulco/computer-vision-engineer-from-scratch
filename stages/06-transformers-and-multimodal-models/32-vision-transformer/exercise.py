"""Cut a photo into patches and rebuild it

Instructions in README.md. Check your work with: python learn.py check 32
"""
import torch
from torch.nn import functional as F


def patchify(x, p):
    """(B, C, H, W) -> (B, number of patches, C * p * p), patches in reading order, each flattened as (C, p, p).
    Raise ValueError if H or W is not a multiple of p."""
    raise NotImplementedError("your turn")


def unpatchify(t, p, h, w):
    """The exact inverse of patchify, for an image of h x w pixels"""
    raise NotImplementedError("your turn")


def resize_positions(pos, new_grid, class_token=True):
    """pos (1, [1 +] g * g, D) learnt on a square grid -> (1, [1 +] gh * gw, D) for new_grid = (gh, gw).

    Bicubic interpolation (align_corners=False) of the grid part; the class token, first, is copied.
    If the grid doesn't change return pos itself.
    """
    raise NotImplementedError("your turn")
