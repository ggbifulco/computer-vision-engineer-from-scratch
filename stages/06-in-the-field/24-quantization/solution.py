"""Integers with a zero point: reference solution"""
import numpy as np


def affine_params(x):
    """(scale, zero_point) mapping the range of x to 0..255, with real = scale * (q - zero_point).

    Widen the range to include zero, and round zero_point to an integer in 0..255.
    If x is all zeros use scale 1.0 and zero point 0.
    """
    low, high = min(float(x.min()), 0.0), max(float(x.max()), 0.0)
    if low == high:
        return 1.0, 0
    scale = (high - low) / 255
    return scale, int(np.clip(round(-low / scale), 0, 255))


def quantize(x, scale, zero):
    """uint8 codes; values outside the range saturate instead of wrapping around."""
    return np.clip(np.round(x / scale) + zero, 0, 255).astype(np.uint8)


def dequantize(q, scale, zero):
    return scale * (q.astype(np.int32) - zero)


def int_matmul(qa, sa, za, qb, sb, zb):
    """Real-valued A @ B from two uint8 matrices, doing the product in int32 (uint8 would overflow)."""
    acc = (qa.astype(np.int32) - za) @ (qb.astype(np.int32) - zb)
    return sa * sb * acc
