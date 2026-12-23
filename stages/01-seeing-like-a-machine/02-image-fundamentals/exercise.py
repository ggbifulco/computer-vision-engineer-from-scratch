"""Resize and map back, to the pixel

Instructions in README.md. Check your work with: python learn.py check 2
"""
import numpy as np


def resize_bilinear(img, height, width):
    """img (H, W) or (H, W, C) -> float array (height, width[, C]).

    Output pixel i samples the input at (i + 0.5) * H / height - 0.5, clamped to [0, H - 1]; same for columns.
    """
    raise NotImplementedError("your turn")


def letterbox_params(h, w, size):
    """(scale, left, top) that fit an h x w image in a square of side `size`, keeping proportions and centring it.
    left and top are floats: (size - w * scale) / 2 and (size - h * scale) / 2."""
    raise NotImplementedError("your turn")


def boxes_to_original(boxes, h, w, size):
    """Boxes (n, 4) as x1, y1, x2, y2 in the letterboxed square -> original image, clipped to its borders."""
    raise NotImplementedError("your turn")
