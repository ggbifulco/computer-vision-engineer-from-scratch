"""Cut a photo into patches and rebuild it: reference solution"""
import torch
from torch.nn import functional as F


def patchify(x, p):
    """(B, C, H, W) -> (B, number of patches, C * p * p), patches in reading order, each flattened as (C, p, p).
    Raise ValueError if H or W is not a multiple of p."""
    b, c, h, w = x.shape
    if h % p or w % p:
        raise ValueError(f"{h}x{w} is not divisible into patches of {p}")
    x = x.reshape(b, c, h // p, p, w // p, p)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * p * p)


def unpatchify(t, p, h, w):
    """The exact inverse of patchify, for an image of h x w pixels"""
    b, n, d = t.shape
    c = d // (p * p)
    return t.reshape(b, h // p, w // p, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)


def resize_positions(pos, new_grid, class_token=True):
    """pos (1, [1 +] g * g, D) learnt on a square grid -> (1, [1 +] gh * gw, D) for new_grid = (gh, gw).

    Bicubic interpolation (align_corners=False) of the grid part; the class token, first, is copied.
    If the grid doesn't change return pos itself.
    """
    n = pos.shape[1] - int(class_token)
    g = int(round(n ** 0.5))
    if tuple(new_grid) == (g, g):
        return pos
    head, grid = pos[:, :int(class_token)], pos[:, int(class_token):]
    grid = grid.reshape(1, g, g, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=tuple(new_grid), mode="bicubic", align_corners=False)
    return torch.cat([head, grid.permute(0, 2, 3, 1).reshape(1, new_grid[0] * new_grid[1], -1)], 1)
