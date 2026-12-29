"""An alarm nobody learns to ignore: reference solution"""
import math

import numpy as np


def ks(a, b):
    """Kolmogorov-Smirnov statistic: the largest gap between the two empirical distribution functions."""
    a, b = np.sort(a), np.sort(b)
    points = np.concatenate([a, b])
    fa = np.searchsorted(a, points, side="right") / len(a)
    fb = np.searchsorted(b, points, side="right") / len(b)
    return float(np.abs(fa - fb).max())


def ks_threshold(n, m, tests, alpha=0.05):
    """Gap above which to reject, Bonferroni-corrected: sqrt(-ln(a / 2) / 2) * sqrt((n + m) / (n m)) with a = alpha / tests"""
    return math.sqrt(-math.log(alpha / tests / 2) / 2) * math.sqrt((n + m) / (n * m))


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
        alerts = []
        for name, values in today.items():
            ref = self.reference[name]
            limit = max(self.min_gap, ks_threshold(len(ref), len(values), len(self.reference)))
            self.streak[name] = self.streak[name] + 1 if ks(ref, values) > limit else 0
            if self.streak[name] == self.days:
                alerts.append(name)
        return sorted(alerts)
