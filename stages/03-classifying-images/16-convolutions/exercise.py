"""Pooling, enlarging a map and working out the cost

Instructions in README.md. Check your work with: python learn.py check 16
"""
import numpy as np


def max_pool(x, k, stride):
    """x (C, H, W) -> maximum of each k x k window; incomplete windows at the border are dropped."""
    raise NotImplementedError("your turn")


def conv_transpose(x, w, stride):
    """x (Cin, H, W), w (Cin, Cout, k, k) -> (Cout, (H - 1) * stride + k, (W - 1) * stride + k).

    Every input pixel stamps the kernel, multiplied by its value, on the output; overlapping stamps add up.
    """
    raise NotImplementedError("your turn")


def cost(cin, cout, k, h, w, separable=False):
    """(parameters, multiplications) without biases, for an output of h x w.

    separable: one k x k filter per input channel, then a 1 x 1 convolution from cin to cout.
    """
    raise NotImplementedError("your turn")
