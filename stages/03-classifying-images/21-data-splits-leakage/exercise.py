"""Splitting by group and over time

Instructions in README.md. Check your work with: python learn.py check 21
"""
import numpy as np


def group_folds(groups, k):
    """Fold number (0..k-1) for each row. Rows of a group share the fold, and folds are balanced by rows:
    take groups from the largest to the smallest (ties: by group value) and give each to the fold with
    fewest rows so far (ties: lowest number). Raise ValueError with fewer groups than folds.
    """
    raise NotImplementedError("your turn")


def time_folds(times, horizon, n_folds, test_size):
    """Walk-forward evaluation. times: numbers, in any order. A row's label becomes known at time + horizon.

    The test windows are the last n_folds consecutive intervals of length test_size, ending at max(times)
    (included in the last one). Return [(train_idx, test_idx)] from the oldest window to the newest:
    for a window (start, end], train holds the rows with time + horizon <= start.
    """
    raise NotImplementedError("your turn")
