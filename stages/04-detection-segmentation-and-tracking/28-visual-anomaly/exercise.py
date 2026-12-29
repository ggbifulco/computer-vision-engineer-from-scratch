"""A quality check with a small memory

Instructions in README.md. Check your work with: python learn.py check 28
"""
import numpy as np


def coreset(descriptions, n):
    """Indices of n descriptions: the first is 0, then each time the one farthest from all those already chosen."""
    raise NotImplementedError("your turn")


def anomaly_map(patches, memory):
    """patches (rows, cols, features), memory (m, features) -> (rows, cols): distance from the nearest memory item."""
    raise NotImplementedError("your turn")


def choose_threshold(good_scores, false_alarms):
    """The smallest of good_scores such that at most floor(false_alarms * n) good pieces are strictly above it."""
    raise NotImplementedError("your turn")


def stopped(pieces, defect_rate, found, false_alarms):
    """(pieces stopped in total, share of them that is really defective). found = share of defects discovered."""
    raise NotImplementedError("your turn")
