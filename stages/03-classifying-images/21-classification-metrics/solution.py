"""The recall you can afford, with its margin: reference solution"""
import numpy as np


def recall_at_precision(y, score, target):
    """Best (recall, threshold) among the rules "positive if score >= threshold" whose precision is >= target.

    Thresholds are the distinct scores: tied rows are accepted together or not at all.
    Return (0.0, None) if no threshold reaches the target.
    """
    order = np.argsort(-score, kind="stable")
    y, s = np.asarray(y)[order], np.asarray(score)[order]
    tp = y.cumsum()
    precision, recall = tp / np.arange(1, len(y) + 1), tp / y.sum()
    ends = np.append(s[1:] != s[:-1], True)  # last row of each group of equal scores
    ok = np.flatnonzero(ends & (precision >= target) & (recall > 0))
    if len(ok) == 0:
        return 0.0, None
    best = ok[recall[ok].argmax()]
    return float(recall[best]), float(s[best])


def bootstrap_interval(metric, y, score, n=1000, level=0.95, seed=0):
    """Percentile interval (low, high) of metric(y, score) over n resamples of the rows with replacement.

    Skip resamples that contain a single class, where most metrics are undefined.
    """
    rng, values = np.random.default_rng(seed), []
    y, score = np.asarray(y), np.asarray(score)
    while len(values) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            values.append(metric(y[i], score[i]))
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)
