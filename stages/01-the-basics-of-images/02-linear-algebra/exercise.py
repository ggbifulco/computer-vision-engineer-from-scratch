"""Finding the main direction by multiplying

Instructions in README.md. Check your work with: python learn.py check 2
"""
import numpy as np


def top_component(A, iters=500, seed=0):
    """Largest singular triplet (u, s, v) of A by power iteration on AᵀA. u and v are unit vectors, s >= 0."""
    raise NotImplementedError("your turn")


def components(A, k):
    """The first k triplets: find one, subtract s * u vᵀ, repeat. Don't modify A. Return U (n, k), S (k,), V (m, k)."""
    raise NotImplementedError("your turn")


def rank_for_energy(singular_values, share):
    """Smallest number of components holding at least `share` of the sum of squared singular values."""
    raise NotImplementedError("your turn")
