"""Softmax and sigmoid that survive any number

Instructions in README.md. Check your work with: python learn.py check 7
"""
import numpy as np


def sigmoid(x):
    """1 / (1 + e^-x) for an array of any shape, with no overflow warning.

    For negative x use the equivalent form e^x / (1 + e^x).
    """
    raise NotImplementedError("your turn")


def logsumexp(z):
    """log(sum(e^z)) along the last axis, which disappears from the result.

    Take the largest value out first: log(sum(e^z)) = m + log(sum(e^(z - m))).
    """
    raise NotImplementedError("your turn")


def log_softmax(z):
    """The logarithm of the softmax along the last axis, same shape as z"""
    raise NotImplementedError("your turn")


def softmax(z, temperature=1.0):
    """Probabilities along the last axis. The temperature divides the scores.

    Raise ValueError if the temperature is not above zero.
    """
    raise NotImplementedError("your turn")
