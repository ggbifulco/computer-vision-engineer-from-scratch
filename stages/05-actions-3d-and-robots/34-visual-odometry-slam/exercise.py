"""From two photos to a map

Instructions in README.md. Check your work with: python learn.py check 34
"""
import numpy as np


def distance(E, a, b):
    """Already written: how far each b falls from the line where E says it should be."""
    A, B = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]
    lines = A @ E.T
    return np.abs((B * lines).sum(1)) / np.maximum(np.linalg.norm(lines[:, :2], axis=1), 1e-12)


def essential(a, b):
    """a, b: (n, 2) directions of the same points in two photos, n >= 8. E (3, 3) with b' E a = 0 and singular values 1, 1, 0."""
    raise NotImplementedError("your turn")


def triangulate(p, q, R, t):
    """The point seen as p by a camera at the origin and as q by a camera with x' = R x + t. (3,) seen from the first."""
    raise NotImplementedError("your turn")


def ransac(a, b, limit, tries, rng):
    """The E most pairs agree with (distance < limit), computed again from all of them. (E, boolean mask of the pairs kept)."""
    raise NotImplementedError("your turn")


def compose(p, m):
    """Pose p = (x, y, angle), then a movement m = (forward, left, turn) as seen from p. The new pose."""
    raise NotImplementedError("your turn")


def relative(p, q):
    """The movement m such that compose(p, m) is q, with the turn between -pi and pi."""
    raise NotImplementedError("your turn")


def close_loop(path, end):
    """path (n, 2): estimated positions; the last one is known to be at `end`. Spread the correction evenly along the path."""
    raise NotImplementedError("your turn")


def ate(found, true):
    """Both (n, 2). Root mean square distance after the rotation and the shift (no scale, no mirror) that fit best."""
    raise NotImplementedError("your turn")
