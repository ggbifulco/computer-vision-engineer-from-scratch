"""From four cameras to a single count: reference solution"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def make_batches(arrivals, size, wait):
    """arrivals: sorted times. [(time it leaves, how many)]. Whoever arrives exactly when the batch leaves is in."""
    out, i = [], 0
    while i < len(arrivals):
        limit = arrivals[i] + wait
        n = 1
        while n < size and i + n < len(arrivals) and arrivals[i + n] <= limit:
            n += 1
        out.append((arrivals[i + n - 1] if n == size else limit, n))
        i += n
    return out


def to_floor(H, boxes):
    """H (3, 3): pixels to metres. boxes (n, 4): x1, y1, x2, y2. Returns (n, 2) in metres."""
    feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3], np.ones(len(boxes))] @ H.T
    return feet[:, :2] / feet[:, 2:]


def clock_shift(a, b, most):
    """a, b (frames, 2): the same person seen by two cameras. The k in -most..most for which a[i] looks like b[i + k]."""

    def gap(k):
        i = np.arange(max(0, -k), min(len(a), len(b) - k))
        return np.linalg.norm(a[i] - b[i + k], axis=1).mean()

    return min(range(-most, most + 1), key=gap)


def fuse(points, cameras, limit):
    """points (n, 2), cameras (n,). Joins the closest pairs first, up to `limit` (included) between two detections.

    A group never contains two detections of the same camera. Returns the list of groups (lists of positions).
    """
    group = list(range(len(points)))
    d = np.linalg.norm(points[:, None] - points[None], axis=2)
    pairs = [(d[i, j], i, j) for i in range(len(points)) for j in range(i) if d[i, j] <= limit]
    for _, i, j in sorted(pairs):
        x = [k for k in range(len(points)) if group[k] == group[i]]
        y = [k for k in range(len(points)) if group[k] == group[j]]
        if group[i] != group[j] and not {cameras[k] for k in x} & {cameras[k] for k in y}:
            for k in y:
                group[k] = group[i]
    return [[k for k in range(len(points)) if group[k] == g] for g in sorted(set(group))]


def handover(left, looks_a, entered, looks_b, trip, spread, noise):
    """Who left (times, looks) -> who entered. {position in left: position in entered}.

    Cost = |look difference|^2 / (4 noise^2) + (time taken - trip)^2 / (2 spread^2).
    Pairs in which somebody enters before leaving are never returned.
    """
    look = ((looks_a[:, None] - looks_b[None]) ** 2).sum(2) / (4 * noise**2)
    took = entered[None] - left[:, None]
    cost = look + (took - trip) ** 2 / (2 * spread**2)
    cost[took <= 0] = 1e9
    return {int(i): int(j) for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < 1e9}


def moved_cameras(gaps, times=3):
    """gaps {(a, b): median distance in metres between two cameras}. Cameras whose mean gap is more than
    `times` the smallest gap of all AND that are the worst in every pair they form. Sorted list."""
    names = sorted({c for pair in gaps for c in pair})
    mean = {c: np.mean([v for pair, v in gaps.items() if c in pair]) for c in names}
    low = min(gaps.values())
    return [c for c in names if mean[c] > times * low and all(mean[c] >= mean[o] for pair in gaps if c in pair for o in pair)]
