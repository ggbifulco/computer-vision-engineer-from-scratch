"""Half an hour of sums before the model: reference solution"""
import math

import numpy as np


def camera(width, defect, speed, pixels_on_defect=4):
    """width and defect in mm, speed in mm per second. (pixels needed across, rounded up; longest exposure in seconds)."""
    mm = defect / pixels_on_defect
    return math.ceil(round(width / mm, 6)), mm / speed


def late_share(times, distance, speed):
    """times: measured seconds to decide. Share of the pieces that reach the ejector (distance mm away) before the decision."""
    return float((np.asarray(times) > distance / speed).mean())


def cheapest(good, bad, bad_share, cost_good, cost_bad):
    """good, bad: scores of good and bad pieces. A piece is thrown away if its score is >= threshold.

    bad_share: how many pieces are bad in real life (not in these lists!). cost_good: throwing away a good piece;
    cost_bad: selling a bad one. (best threshold, average cost per piece). np.inf means: throw nothing away.
    """
    best = (np.inf, bad_share * cost_bad)
    for t in np.unique(np.r_[good, bad]):
        cost = (1 - bad_share) * (good >= t).mean() * cost_good + bad_share * (bad < t).mean() * cost_bad
        if cost < best[1]:
            best = (float(t), float(cost))
    return best


def evidence(rate, confidence=0.95):
    """How many bad pieces must be caught, all of them, to say with this confidence that the miss rate is below `rate`."""
    return math.ceil(math.log(1 - confidence) / math.log(1 - rate))


def tiles(width, height, side, overlap):
    """Squares of `side` pixels, neighbours sharing at least `overlap` pixels, needed to cover a whole photo."""
    def along(n):
        return 1 if n <= side else 1 + math.ceil((n - side) / (side - overlap))

    return along(width) * along(height)


def keep(scores, threshold, margin, share, rng):
    """Boolean mask: every score >= threshold, every one closer than margin to it, and `share` of all the others at random."""
    must = (scores >= threshold) | (np.abs(scores - threshold) < margin)
    return must | (rng.random(len(scores)) < share)
