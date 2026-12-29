"""Softmax and sigmoid that survive any number: reference solution"""
import numpy as np


def sigmoid(x):
    """1 / (1 + e^-x) for an array of any shape, with no overflow warning.

    For negative x use the equivalent form e^x / (1 + e^x).
    """
    x = np.asarray(x, dtype=float)
    small = np.exp(-np.abs(x))  # always between 0 and 1
    return np.where(x >= 0, 1 / (1 + small), small / (1 + small))


def logsumexp(z):
    """log(sum(e^z)) along the last axis, which disappears from the result.

    Take the largest value out first: log(sum(e^z)) = m + log(sum(e^(z - m))).
    """
    z = np.asarray(z, dtype=float)
    m = z.max(axis=-1, keepdims=True)
    return m[..., 0] + np.log(np.exp(z - m).sum(axis=-1))


def log_softmax(z):
    """The logarithm of the softmax along the last axis, same shape as z"""
    z = np.asarray(z, dtype=float)
    return z - logsumexp(z)[..., None]


def softmax(z, temperature=1.0):
    """Probabilities along the last axis. The temperature divides the scores.

    Raise ValueError if the temperature is not above zero.
    """
    if temperature <= 0:
        raise ValueError("temperature must be above zero")
    return np.exp(log_softmax(np.asarray(z, dtype=float) / temperature))
