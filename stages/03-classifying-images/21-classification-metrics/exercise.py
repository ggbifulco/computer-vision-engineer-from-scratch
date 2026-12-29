"""The recall you can afford, with its margin

Instructions in README.md. Check your work with: python learn.py check 21
"""
import numpy as np


def recall_at_precision(y, score, target):
    """Best (recall, threshold) among the rules "positive if score >= threshold" whose precision is >= target.

    Thresholds are the distinct scores: tied rows are accepted together or not at all.
    Return (0.0, None) if no threshold reaches the target.
    """
    raise NotImplementedError("your turn")


def bootstrap_interval(metric, y, score, n=1000, level=0.95, seed=0):
    """Percentile interval (low, high) of metric(y, score) over n resamples of the rows with replacement.

    Skip resamples that contain a single class, where most metrics are undefined.
    """
    raise NotImplementedError("your turn")
