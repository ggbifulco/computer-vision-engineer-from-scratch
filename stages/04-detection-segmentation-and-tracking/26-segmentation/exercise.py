"""Segment an image that is too large

Instructions in README.md. Check your work with: python learn.py check 26
"""
import numpy as np


def starts(length, tile, overlap):
    """First pixel of each tile along one side: step = tile - overlap, and the last tile is moved back to end exactly
    at the border. If length <= tile return [0]."""
    raise NotImplementedError("your turn")


def predict_tiled(image, predict, tile, overlap):
    """image (H, W) -> probability map (H, W), calling predict only on (tile, tile) arrays.

    Smaller images are padded with zeros at the bottom and right, then cropped back. Overlapping predictions are averaged
    with weights that peak at the centre: w(i, j) = r(i) * r(j), with r(i) = min(i, tile - 1 - i) + 1.
    """
    raise NotImplementedError("your turn")


def mean_dice(predicted, truth):
    """Average over images (n, H, W) of 2|A∩B| / (|A| + |B|); an image empty in both counts 1."""
    raise NotImplementedError("your turn")
