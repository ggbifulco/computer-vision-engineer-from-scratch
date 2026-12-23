"""Resize and map back, to the pixel: reference solution"""
import numpy as np


def resize_bilinear(img, height, width):
    """img (H, W) or (H, W, C) -> float array (height, width[, C]).

    Output pixel i samples the input at (i + 0.5) * H / height - 0.5, clamped to [0, H - 1]; same for columns.
    """
    img = np.asarray(img, float)

    def axis(n_out, n_in):
        pos = np.clip((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0, n_in - 1)
        low = np.floor(pos).astype(int)
        return low, np.minimum(low + 1, n_in - 1), pos - low
    y0, y1, wy = axis(height, img.shape[0])
    x0, x1, wx = axis(width, img.shape[1])
    extra = (1,) * (img.ndim - 2)
    wy, wx = wy.reshape(-1, 1, *extra), wx.reshape(1, -1, *extra)
    top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bottom = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    return top * (1 - wy) + bottom * wy


def letterbox_params(h, w, size):
    """(scale, left, top) that fit an h x w image in a square of side `size`, keeping proportions and centring it.
    left and top are floats: (size - w * scale) / 2 and (size - h * scale) / 2."""
    s = size / max(h, w)
    return s, (size - w * s) / 2, (size - h * s) / 2


def boxes_to_original(boxes, h, w, size):
    """Boxes (n, 4) as x1, y1, x2, y2 in the letterboxed square -> original image, clipped to its borders."""
    s, left, top = letterbox_params(h, w, size)
    out = (np.asarray(boxes, float) - [left, top, left, top]) / s
    return np.clip(out, 0, [w, h, w, h])
