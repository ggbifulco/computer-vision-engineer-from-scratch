"""Finding the closest points with little memory: reference solution"""
import numpy as np


def pairwise_distances(A, B):
    """Euclidean distances between rows of A (n, d) and rows of B (m, d), shape (n, m).

    Never create a three-dimensional array. Rounding can make a squared distance
    slightly negative: the result must not contain NaN.
    """
    sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
    return np.sqrt(np.maximum(sq, 0))


def nearest(A, B, k):
    """Indices (n, k) of the k rows of B closest to each row of A, closest first.

    Use np.argpartition, then sort only the k survivors.
    """
    D = pairwise_distances(A, B)
    if k < B.shape[0]:
        idx = np.argpartition(D, k - 1, axis=1)[:, :k]
    else:
        idx = np.tile(np.arange(B.shape[0]), (len(A), 1))
    order = np.take_along_axis(D, idx, 1).argsort(1)
    return np.take_along_axis(idx, order, 1)
