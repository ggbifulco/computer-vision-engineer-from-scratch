"""A quality check with a small memory: reference solution"""
import numpy as np


def coreset(descriptions, n):
    """Indices of n descriptions: the first is 0, then each time the one farthest from all those already chosen."""
    x = np.asarray(descriptions, float)
    chosen = [0]
    d = np.linalg.norm(x - x[0], axis=1)
    while len(chosen) < n:
        chosen.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(x - x[chosen[-1]], axis=1))
    return chosen


def anomaly_map(patches, memory):
    """patches (rows, cols, features), memory (m, features) -> (rows, cols): distance from the nearest memory item."""
    patches = np.asarray(patches, float)
    flat = patches.reshape(-1, patches.shape[-1])
    d = np.linalg.norm(flat[:, None] - np.asarray(memory, float)[None], axis=2)
    return d.min(1).reshape(patches.shape[:2])


def choose_threshold(good_scores, false_alarms):
    """The smallest of good_scores such that at most floor(false_alarms * n) good pieces are strictly above it."""
    s = np.sort(good_scores)
    return float(s[len(s) - 1 - int(np.floor(false_alarms * len(s) + 1e-9))])


def stopped(pieces, defect_rate, found, false_alarms):
    """(pieces stopped in total, share of them that is really defective). found = share of defects discovered."""
    bad = pieces * defect_rate
    real, wrong = bad * found, (pieces - bad) * false_alarms
    total = real + wrong
    return total, real / total if total else 0.0
