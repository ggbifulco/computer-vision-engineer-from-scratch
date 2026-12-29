"""Half an hour of sums before the model

Instructions in README.md. Check your work with: python learn.py check 57
"""
import math

import numpy as np


def camera(width, defect, speed, pixels_on_defect=4):
    """width and defect in mm, speed in mm per second. (pixels needed across, rounded up; longest exposure in seconds)."""
    raise NotImplementedError("your turn")


def late_share(times, distance, speed):
    """times: measured seconds to decide. Share of the pieces that reach the ejector (distance mm away) before the decision."""
    raise NotImplementedError("your turn")


def cheapest(good, bad, bad_share, cost_good, cost_bad):
    """good, bad: scores of good and bad pieces. A piece is thrown away if its score is >= threshold.

    bad_share: how many pieces are bad in real life (not in these lists!). cost_good: throwing away a good piece;
    cost_bad: selling a bad one. (best threshold, average cost per piece). np.inf means: throw nothing away.
    """
    raise NotImplementedError("your turn")


def evidence(rate, confidence=0.95):
    """How many bad pieces must be caught, all of them, to say with this confidence that the miss rate is below `rate`."""
    raise NotImplementedError("your turn")


def tiles(width, height, side, overlap):
    """Squares of `side` pixels, neighbours sharing at least `overlap` pixels, needed to cover a whole photo."""
    raise NotImplementedError("your turn")


def keep(scores, threshold, margin, share, rng):
    """Boolean mask: every score >= threshold, every one closer than margin to it, and `share` of all the others at random."""
    raise NotImplementedError("your turn")
