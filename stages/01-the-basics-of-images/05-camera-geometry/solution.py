"""Depth from two views: reference solution"""
import numpy as np


def projection_matrix(K, R, t):
    """P = K [R | t], shape (3, 4)"""
    return K @ np.c_[R, t]


def project(P, points):
    """Points (n, 3) -> pixels (n, 2)"""
    q = np.c_[points, np.ones(len(points))] @ P.T
    return q[:, :2] / q[:, 2:]


def triangulate(P1, P2, pix1, pix2):
    """3D points (n, 3) from matching pixels (n, 2) in two views.

    For each view, u * P[2] - P[0] and v * P[2] - P[1] vanish on the homogeneous point:
    stack the four rows and take the right singular vector of the smallest singular value.
    """
    out = []
    for (u1, v1), (u2, v2) in zip(pix1, pix2):
        A = np.array([u1 * P1[2] - P1[0], v1 * P1[2] - P1[1], u2 * P2[2] - P2[0], v2 * P2[2] - P2[1]])
        X = np.linalg.svd(A)[2][-1]
        out.append(X[:3] / X[3])
    return np.array(out)


def good_matches(P1, P2, pix1, pix2, tol=2.0):
    """Boolean (n,): the triangulated point reprojects within tol pixels in both views and lies in front of both
    cameras (positive third homogeneous coordinate)."""
    X = triangulate(P1, P2, pix1, pix2)
    ok = np.ones(len(X), bool)
    for P, pix in ((P1, pix1), (P2, pix2)):
        ok &= np.linalg.norm(project(P, X) - pix, axis=1) < tol
        ok &= (np.c_[X, np.ones(len(X))] @ P[2]) > 0
    return ok
