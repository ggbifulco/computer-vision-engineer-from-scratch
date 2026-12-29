"""From four cameras to a single count

Instructions in README.md. Check your work with: python learn.py check 32
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def make_batches(arrivals, size, wait):
    """arrivals: sorted times. [(time it leaves, how many)]. Whoever arrives exactly when the batch leaves is in."""
    raise NotImplementedError("your turn")


def to_floor(H, boxes):
    """H (3, 3): pixels to metres. boxes (n, 4): x1, y1, x2, y2. Returns (n, 2) in metres."""
    raise NotImplementedError("your turn")


def clock_shift(a, b, most):
    """a, b (frames, 2): the same person seen by two cameras. The k in -most..most for which a[i] looks like b[i + k]."""

    raise NotImplementedError("your turn")


def fuse(points, cameras, limit):
    """points (n, 2), cameras (n,). Joins the closest pairs first, up to `limit` (included) between two detections.

    A group never contains two detections of the same camera. Returns the list of groups (lists of positions).
    """
    raise NotImplementedError("your turn")


def handover(left, looks_a, entered, looks_b, trip, spread, noise):
    """Who left (times, looks) -> who entered. {position in left: position in entered}.

    Cost = |look difference|^2 / (4 noise^2) + (time taken - trip)^2 / (2 spread^2).
    Pairs in which somebody enters before leaving are never returned.
    """
    raise NotImplementedError("your turn")


def moved_cameras(gaps, times=3):
    """gaps {(a, b): median distance in metres between two cameras}. Cameras whose mean gap is more than
    `times` the smallest gap of all AND that are the worst in every pair they form. Sorted list."""
    raise NotImplementedError("your turn")
