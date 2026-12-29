"""Finds the jar in a photo and says how much it looks cracked"""
import numpy as np

STEPS = ((0, 1), (1, 0), (1, 1), (1, -1))  # along a row, along a column, the two diagonals


def find_jar(image):
    """Box of the jar (top, bottom, left, right). Works on a photo four times smaller, to be faster"""
    small = image[::4, ::4].max(axis=2) > 45
    small[:5, :5] = False  # the white card is not a jar
    rows, cols = np.flatnonzero(small.mean(1) > 0.1), np.flatnonzero(small.mean(0) > 0.1)
    return rows[0] * 4, rows[-1] * 4, cols[0] * 4, cols[0] * 4 + 60


def crack_score(image, box):
    """The strongest thin bright line, in the blue channel: a pixel and its neighbours along the line,
    compared with what is beside them"""
    top, bottom, left, right = box
    blue = image[top + 6:bottom - 6, left + 6:right - 6, 2].astype(float)
    best = 0.0
    for r in range(6, blue.shape[0] - 6, 2):
        for c in range(6, blue.shape[1] - 6, 2):
            for dr, dc in STEPS:
                line = [blue[r + k * dr, c + k * dc] for k in range(-4, 5)]
                one = [blue[r + k * dr + 2 * dc, c + k * dc - 2 * dr] for k in range(-4, 5)]
                two = [blue[r + k * dr - 2 * dc, c + k * dc + 2 * dr] for k in range(-4, 5)]
                best = max(best, (2 * sum(line) - sum(one) - sum(two)) / 18)
    return best


def calibrate(photos, cracked):
    """The threshold that makes fewest mistakes on the archive"""
    scores = np.array([crack_score(p, find_jar(p)) for p in photos])
    options = np.unique(scores)
    return float(options[np.argmin([((scores > t) != cracked).sum() for t in options])])
