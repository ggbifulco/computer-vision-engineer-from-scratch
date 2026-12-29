"""Finding the closest points with little memory

Instructions in README.md. Check your work with: python learn.py check 1
"""
import numpy as np


def pairwise_distances(A, B):
    """Euclidean distances between rows of A (n, d) and rows of B (m, d), shape (n, m).

    Never create a three-dimensional array. Rounding can make a squared distance
    slightly negative: the result must not contain NaN.
    """
    raise NotImplementedError("your turn")


def nearest(A, B, k):
    """Indices (n, k) of the k rows of B closest to each row of A, closest first.

    Use np.argpartition, then sort only the k survivors.
    """
    raise NotImplementedError("your turn")
