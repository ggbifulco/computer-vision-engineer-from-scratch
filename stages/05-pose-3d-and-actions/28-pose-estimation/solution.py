"""Count repetitions even when a point disappears: reference solution"""
import numpy as np


def angle(a, b, c):
    """Angle at b in degrees, between the arrows b->a and b->c. The inputs are (x, y) pairs."""
    u, v = np.subtract(a, b), np.subtract(c, b)
    cos = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def knee_angles(points, scores, hip=0, knee=1, ankle=2, limit=0.3):
    """points (frames, joints, 2) and scores (frames, joints) -> array of angles, one per frame.

    The angle is nan when any of the three joints has a score below limit.
    """
    three = [hip, knee, ankle]
    return np.array([angle(*p[three]) if s[three].min() >= limit else np.nan
                     for p, s in zip(np.asarray(points, float), np.asarray(scores, float))])


def count_reps(angles, low=100, high=150):
    """How many times the angle goes below low and then comes back above high. nan frames are skipped."""
    down, reps = False, 0
    for a in angles:
        if a < low:
            down = True
        elif a > high and down:
            down, reps = False, reps + 1
    return reps


def oks(predicted, truth, visible, area, k):
    """Mean over the visible points of exp(-d² / (2 · area · k²)), with d the distance and k the tolerance of each point.

    predicted and truth are (joints, 2), visible (joints,) booleans, k (joints,). With no visible point return nan.
    """
    visible = np.asarray(visible, bool)
    if not visible.any():
        return float("nan")
    d2 = (np.subtract(predicted, truth) ** 2).sum(1)
    return float(np.exp(-d2 / (2 * area * np.asarray(k, float) ** 2))[visible].mean())
