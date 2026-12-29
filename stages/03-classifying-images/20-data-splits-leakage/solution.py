"""Splitting by group and over time: reference solution"""
import numpy as np


def group_folds(groups, k):
    """Fold number (0..k-1) for each row. Rows of a group share the fold, and folds are balanced by rows:
    take groups from the largest to the smallest (ties: by group value) and give each to the fold with
    fewest rows so far (ties: lowest number). Raise ValueError with fewer groups than folds.
    """
    names, inverse, count = np.unique(groups, return_inverse=True, return_counts=True)
    if len(names) < k:
        raise ValueError("fewer groups than folds")
    load, fold_of = np.zeros(k, int), np.zeros(len(names), int)
    for g in np.argsort(-count, kind="stable"):
        fold_of[g] = load.argmin()
        load[fold_of[g]] += count[g]
    return fold_of[inverse]


def time_folds(times, horizon, n_folds, test_size):
    """Walk-forward evaluation. times: numbers, in any order. A row's label becomes known at time + horizon.

    The test windows are the last n_folds consecutive intervals of length test_size, ending at max(times)
    (included in the last one). Return [(train_idx, test_idx)] from the oldest window to the newest:
    for a window (start, end], train holds the rows with time + horizon <= start.
    """
    times = np.asarray(times)
    end, folds = times.max(), []
    for i in range(n_folds, 0, -1):
        start = end - i * test_size
        test = np.flatnonzero((times > start) & (times <= start + test_size))
        folds.append((np.flatnonzero(times + horizon <= start), test))
    return folds
