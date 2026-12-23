"""Integers with a zero point

Instructions in README.md. Check your work with: python learn.py check 24
"""
import numpy as np


def affine_params(x):
    """(scale, zero_point) mapping the range of x to 0..255, with real = scale * (q - zero_point).

    Widen the range to include zero, and round zero_point to an integer in 0..255.
    If x is all zeros use scale 1.0 and zero point 0.
    """
    raise NotImplementedError("your turn")


def quantize(x, scale, zero):
    """uint8 codes; values outside the range saturate instead of wrapping around."""
    raise NotImplementedError("your turn")


def dequantize(q, scale, zero):
    raise NotImplementedError("your turn")


def int_matmul(qa, sa, za, qb, sb, zb):
    """Real-valued A @ B from two uint8 matrices, doing the product in int32 (uint8 would overflow)."""
    raise NotImplementedError("your turn")
