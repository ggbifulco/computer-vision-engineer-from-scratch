"""Segment an image that is too large: reference solution"""
import numpy as np


def starts(length, tile, overlap):
    """First pixel of each tile along one side: step = tile - overlap, and the last tile is moved back to end exactly
    at the border. If length <= tile return [0]."""
    if length <= tile:
        return [0]
    out = list(range(0, length - tile, tile - overlap))
    return out + [length - tile]


def predict_tiled(image, predict, tile, overlap):
    """image (H, W) -> probability map (H, W), calling predict only on (tile, tile) arrays.

    Smaller images are padded with zeros at the bottom and right, then cropped back. Overlapping predictions are averaged
    with weights that peak at the centre: w(i, j) = r(i) * r(j), with r(i) = min(i, tile - 1 - i) + 1.
    """
    h, w = image.shape
    padded = np.pad(image, ((0, max(0, tile - h)), (0, max(0, tile - w))))
    ramp = np.minimum(np.arange(tile), np.arange(tile)[::-1]) + 1.0
    weight = np.outer(ramp, ramp)
    total, norm = np.zeros(padded.shape), np.zeros(padded.shape)
    for y in starts(padded.shape[0], tile, overlap):
        for x in starts(padded.shape[1], tile, overlap):
            area = np.s_[y:y + tile, x:x + tile]
            total[area] += weight * predict(padded[area])
            norm[area] += weight
    return (total / norm)[:h, :w]


def mean_dice(predicted, truth):
    """Average over images (n, H, W) of 2|A∩B| / (|A| + |B|); an image empty in both counts 1."""
    scores = []
    for p, t in zip(np.asarray(predicted, bool), np.asarray(truth, bool)):
        size = p.sum() + t.sum()
        scores.append(2 * (p & t).sum() / size if size else 1.0)
    return float(np.mean(scores))
