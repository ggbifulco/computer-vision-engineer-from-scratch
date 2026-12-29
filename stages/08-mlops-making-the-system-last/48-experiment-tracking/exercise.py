"""Is B really better than A?

Instructions in README.md. Check your work with: python learn.py check 48
"""
from itertools import product

import numpy as np


def sign_flip_p(differences):
    """Exact two-sided p-value of a mean difference: the share of all 2ⁿ sign assignments whose |mean|
    is at least the observed one (allow 1e-12 of tolerance)."""
    raise NotImplementedError("your turn")


def compare(a, b, alpha=0.05):
    """a, b: dict split -> score (higher is better). Use only the splits both have; at least 2, else ValueError.

    Return {"splits", "delta": mean(b - a), "p", "verdict"}: "better", "worse" or "indistinguishable".
    """
    raise NotImplementedError("your turn")


def flatten(params, prefix=""):
    """{"model": {"depth": 3}, "lr": 0.1} -> {"model.depth": 3, "lr": 0.1}, for searchable logs.
    Empty dicts are kept as values."""
    raise NotImplementedError("your turn")
