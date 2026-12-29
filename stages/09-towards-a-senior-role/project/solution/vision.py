"""Finds the jar in a photo and says how much it looks cracked"""
import numpy as np

STEPS = ((0, 1), (1, 0), (1, 1), (1, -1))  # along a row, along a column, the two diagonals
CARD = 230.0  # how bright the white card is with a new lamp


def light(image):
    """How much light there is, compared with a new lamp, from the white card in the corner"""
    return float(image[2:14, 2:14].mean()) / CARD


def find_jar(image):
    """Box of the jar (top, bottom, left, right), or None. Works on a photo four times smaller, to be faster"""
    small = image[::4, ::4].max(axis=2) > 45 * max(light(image), 0.1)
    small[:5, :5] = False  # the white card is not a jar
    rows, cols = np.flatnonzero(small.mean(1) > 0.1), np.flatnonzero(small.mean(0) > 0.1)
    if len(rows) < 25 or len(cols) < 17:
        return None
    return rows[0] * 4, rows[-1] * 4 + 4, cols[0] * 4, cols[-1] * 4 + 4


def crack_score(image, box, blue_at):
    """The strongest thin bright line in the blue channel. blue_at: 0 for the camera, 2 for the archive"""
    top, bottom, left, right = box
    blue = image[top + 6:bottom - 6, left + 6:right - 6, blue_at].astype(np.float32) / max(light(image), 0.1)
    best = 0.0
    for dr, dc in STEPS:  # whole images moved by k steps, instead of one pixel at a time
        line = sum(np.roll(blue, (-k * dr, -k * dc), (0, 1)) for k in range(-4, 5))
        beside = np.roll(line, (-2 * dc, 2 * dr), (0, 1)) + np.roll(line, (2 * dc, -2 * dr), (0, 1))
        best = max(best, float((2 * line - beside)[6:-6, 6:-6].max()) / 18)
    return best


def calibrate(photos, cracked):
    """The threshold that makes fewest mistakes on the archive"""
    scores = np.array([crack_score(p, find_jar(p), blue_at=2) for p in photos])
    options = np.unique(scores)
    return float(options[np.argmin([((scores > t) != cracked).sum() for t in options])])
