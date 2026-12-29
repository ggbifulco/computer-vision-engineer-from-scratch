"""An honest comparison between two models

Instructions in README.md. Check your work with: python learn.py check 10
"""
import math

import numpy as np


def bootstrap_interval(values, metric=np.mean, level=0.95, repeats=5000, seed=0):
    """(low, high) interval of metric(values), with the percentile bootstrap.

    metric takes a one-dimensional array and returns a number.
    Raise ValueError if there are no values.
    """
    raise NotImplementedError("your turn")


def paired_p_value(a, b, repeats=10_000, seed=0):
    """How often a random swap of the two models gives a mean difference at least as large.

    a and b hold the scores of the two models on the same questions, in the same order.
    Look at the size of the difference, not its sign. Count the observed data as one of the
    swaps, (count + 1) / (repeats + 1), so that the result is never exactly zero.
    Raise ValueError if the two lengths differ.
    """
    raise NotImplementedError("your turn")


def questions_needed(p, margin):
    """Smallest number of questions for which the 95% interval of an accuracy p
    is no wider than ± margin. Use 1.96 standard errors."""
    raise NotImplementedError("your turn")
