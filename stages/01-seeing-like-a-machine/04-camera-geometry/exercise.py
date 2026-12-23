"""Depth from two views

Instructions in README.md. Check your work with: python learn.py check 4
"""
import numpy as np


def projection_matrix(K, R, t):
    """P = K [R | t], shape (3, 4)"""
    raise NotImplementedError("your turn")


def project(P, points):
    """Points (n, 3) -> pixels (n, 2)"""
    raise NotImplementedError("your turn")


def triangulate(P1, P2, pix1, pix2):
    """3D points (n, 3) from matching pixels (n, 2) in two views.

    For each view, u * P[2] - P[0] and v * P[2] - P[1] vanish on the homogeneous point:
    stack the four rows and take the right singular vector of the smallest singular value.
    """
    raise NotImplementedError("your turn")


def good_matches(P1, P2, pix1, pix2, tol=2.0):
    """Boolean (n,): the triangulated point reprojects within tol pixels in both views and lies in front of both
    cameras (positive third homogeneous coordinate)."""
    raise NotImplementedError("your turn")
