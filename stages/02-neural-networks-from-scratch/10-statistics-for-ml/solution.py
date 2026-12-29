"""An honest comparison between two models: reference solution"""
import math

import numpy as np


def bootstrap_interval(values, metric=np.mean, level=0.95, repeats=5000, seed=0):
    """(low, high) interval of metric(values), with the percentile bootstrap.

    metric takes a one-dimensional array and returns a number.
    Raise ValueError if there are no values.
    """
    values = np.asarray(values)
    if values.size == 0:
        raise ValueError("no values")
    rng = np.random.default_rng(seed)
    results = [metric(values[rng.integers(0, len(values), len(values))]) for _ in range(repeats)]
    tail = (1 - level) / 2
    low, high = np.quantile(results, [tail, 1 - tail])
    return float(low), float(high)


def paired_p_value(a, b, repeats=10_000, seed=0):
    """How often a random swap of the two models gives a mean difference at least as large.

    a and b hold the scores of the two models on the same questions, in the same order.
    Look at the size of the difference, not its sign. Count the observed data as one of the
    swaps, (count + 1) / (repeats + 1), so that the result is never exactly zero.
    Raise ValueError if the two lengths differ.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("the two models must answer the same questions")
    difference = b - a
    signs = np.random.default_rng(seed).choice([-1, 1], size=(repeats, len(difference)))
    by_chance = np.abs((signs * difference).mean(axis=1))
    count = (by_chance >= abs(difference.mean()) - 1e-12).sum()  # 1e-12: do not lose ties to rounding
    return float((count + 1) / (repeats + 1))


def questions_needed(p, margin):
    """Smallest number of questions for which the 95% interval of an accuracy p
    is no wider than ± margin. Use 1.96 standard errors."""
    return math.ceil(p * (1 - p) * (1.96 / margin) ** 2 - 1e-9)
