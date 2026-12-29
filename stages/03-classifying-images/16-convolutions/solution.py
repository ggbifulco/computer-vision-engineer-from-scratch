"""Pooling, enlarging a map and working out the cost: reference solution"""
import numpy as np


def max_pool(x, k, stride):
    """x (C, H, W) -> maximum of each k x k window; incomplete windows at the border are dropped."""
    win = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))[:, ::stride, ::stride]
    return win.max((-1, -2))


def conv_transpose(x, w, stride):
    """x (Cin, H, W), w (Cin, Cout, k, k) -> (Cout, (H - 1) * stride + k, (W - 1) * stride + k).

    Every input pixel stamps the kernel, multiplied by its value, on the output; overlapping stamps add up.
    """
    cin, h, wd = x.shape
    k = w.shape[-1]
    out = np.zeros((w.shape[1], (h - 1) * stride + k, (wd - 1) * stride + k))
    for i in range(h):
        for j in range(wd):
            out[:, i * stride:i * stride + k, j * stride:j * stride + k] += np.einsum("c,cokl->okl", x[:, i, j], w)
    return out


def cost(cin, cout, k, h, w, separable=False):
    """(parameters, multiplications) without biases, for an output of h x w.

    separable: one k x k filter per input channel, then a 1 x 1 convolution from cin to cout.
    """
    params = cin * k * k + cin * cout if separable else cin * cout * k * k
    return params, params * h * w
