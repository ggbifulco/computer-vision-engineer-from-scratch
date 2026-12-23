"""Count crossings, rescue weak detections

Instructions in README.md. Check your work with: python learn.py check 17
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def match(similarity, minimum):
    """Best one-to-one assignment for a (tracks, detections) matrix. Return [(track, detection)] sorted by track,
    without the pairs below minimum."""
    raise NotImplementedError("your turn")


def two_rounds(similarity, scores, high=0.6, low=0.1, minimum=0.3):
    """ByteTrack association. First match all the tracks with detections scoring >= high, then the tracks left over with
    detections in [low, high). Return (pairs sorted by track, detections that start a new track):
    only unmatched HIGH detections may start one."""
    raise NotImplementedError("your turn")


class LineCounter:
    """Counts tracks crossing the line from point a to point b (treated as infinite)."""

    def __init__(self, a, b, margin=5.0):
        self.a, self.b, self.margin = np.asarray(a, float), np.asarray(b, float), margin
        self.side, self.forward, self.backward = {}, 0, 0

    def update(self, positions):
        """positions: dict id -> (x, y) for this frame.

        signed distance = cross(b - a, p - a) / |b - a|. A track is on a side (+1 / -1) only when it is at least `margin`
        away; closer than that keep its previous side. Going from -1 to +1 adds to forward, from +1 to -1 to backward.
        """
        raise NotImplementedError("your turn")
