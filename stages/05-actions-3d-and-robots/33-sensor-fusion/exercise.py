"""An honest filter

Instructions in README.md. Check your work with: python learn.py check 33
"""
import numpy as np


def fuse(a, Pa, b, Pb):
    """Two estimates (n,) with covariances (n, n). (best estimate, its covariance)."""
    raise NotImplementedError("your turn")


def align(a, b):
    """Matching points (n, 3). (R, t) such that a @ R.T + t is as close as possible to b. R is a true rotation."""
    raise NotImplementedError("your turn")


def predict(x, P, accel, dt, noise):
    """State x = (place, speed). accel is constant during dt; noise is its standard deviation.

    New place = place + speed dt + accel dt^2 / 2. Covariance: F P F' + G G' noise^2 with G = (dt^2 / 2, dt).
    """
    raise NotImplementedError("your turn")


def correct(x, P, z, H, r, gate=9.0):
    """z: one number measured, expected to be H @ x, with standard deviation r. (x, P, True if it was used)."""
    raise NotImplementedError("your turn")


def replay(states, accels, dt, noise, when, z, H, r):
    """states[i] = (x, P) after i predictions; accels[i] leads from states[i] to states[i + 1].

    z was measured at states[when] but arrives now. Returns the corrected (x, P) of now.
    """
    raise NotImplementedError("your turn")


def honest(errors, variances):
    """Share of the errors whose size is at most twice the declared standard deviation."""
    raise NotImplementedError("your turn")
