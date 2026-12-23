"""Count crossings, rescue weak detections: reference solution"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def match(similarity, minimum):
    """Best one-to-one assignment for a (tracks, detections) matrix. Return [(track, detection)] sorted by track,
    without the pairs below minimum."""
    rows, cols = linear_sum_assignment(-np.asarray(similarity))
    return [(int(r), int(c)) for r, c in zip(rows, cols) if similarity[r, c] >= minimum]


def two_rounds(similarity, scores, high=0.6, low=0.1, minimum=0.3):
    """ByteTrack association. First match all the tracks with detections scoring >= high, then the tracks left over with
    detections in [low, high). Return (pairs sorted by track, detections that start a new track):
    only unmatched HIGH detections may start one."""
    similarity, scores = np.asarray(similarity, float), np.asarray(scores)
    strong, weak = np.flatnonzero(scores >= high), np.flatnonzero((scores >= low) & (scores < high))
    pairs = [(t, int(strong[d])) for t, d in match(similarity[:, strong], minimum)]
    left = [t for t in range(len(similarity)) if t not in {p[0] for p in pairs}]
    pairs += [(left[t], int(weak[d])) for t, d in match(similarity[np.ix_(left, weak)], minimum)]
    used = {d for _, d in pairs}
    return sorted(pairs), [int(d) for d in strong if d not in used]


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
        d = self.b - self.a
        for i, p in positions.items():
            r = np.asarray(p, float) - self.a
            distance = (d[0] * r[1] - d[1] * r[0]) / np.hypot(*d)
            if abs(distance) < self.margin:
                continue
            side = 1 if distance > 0 else -1
            if self.side.get(i, side) != side:
                if side > 0:
                    self.forward += 1
                else:
                    self.backward += 1
            self.side[i] = side
