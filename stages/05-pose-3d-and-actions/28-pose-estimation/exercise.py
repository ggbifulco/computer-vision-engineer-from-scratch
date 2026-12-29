"""Count repetitions even when a point disappears

Instructions in README.md. Check your work with: python learn.py check 28
"""
import numpy as np


def angle(a, b, c):
    """Angle at b in degrees, between the arrows b->a and b->c. The inputs are (x, y) pairs."""
    raise NotImplementedError("your turn")


def knee_angles(points, scores, hip=0, knee=1, ankle=2, limit=0.3):
    """points (frames, joints, 2) and scores (frames, joints) -> array of angles, one per frame.

    The angle is nan when any of the three joints has a score below limit.
    """
    raise NotImplementedError("your turn")


def count_reps(angles, low=100, high=150):
    """How many times the angle goes below low and then comes back above high. nan frames are skipped."""
    raise NotImplementedError("your turn")


def oks(predicted, truth, visible, area, k):
    """Mean over the visible points of exp(-d² / (2 · area · k²)), with d the distance and k the tolerance of each point.

    predicted and truth are (joints, 2), visible (joints,) booleans, k (joints,). With no visible point return nan.
    """
    raise NotImplementedError("your turn")
