"""An alarm nobody learns to ignore

Instructions in README.md. Check your work with: python learn.py check 52
"""
import math

import numpy as np


def ks(a, b):
    """Kolmogorov-Smirnov statistic: the largest gap between the two empirical distribution functions."""
    raise NotImplementedError("your turn")


def ks_threshold(n, m, tests, alpha=0.05):
    """Gap above which to reject, Bonferroni-corrected: sqrt(-ln(a / 2) / 2) * sqrt((n + m) / (n m)) with a = alpha / tests"""
    raise NotImplementedError("your turn")


class Monitor:
    """Watches many features and alerts on large, persistent drift."""

    def __init__(self, reference, min_gap=0.1, days=3):
        self.reference, self.min_gap, self.days = reference, min_gap, days  # reference: dict name -> array
        self.streak = {name: 0 for name in reference}

    def check(self, today):
        """today: dict name -> array. A feature drifts if its gap exceeds both ks_threshold and min_gap.

        Return the sorted names that have drifted for exactly `days` checks in a row (one alert per episode).
        A quiet day resets the count; a feature absent from `today` keeps its count.
        """
        raise NotImplementedError("your turn")
