"""Finding the main direction by multiplying: reference solution"""
import numpy as np


def top_component(A, iters=500, seed=0):
    """Largest singular triplet (u, s, v) of A by power iteration on AᵀA. u and v are unit vectors, s >= 0."""
    v = np.random.default_rng(seed).normal(size=A.shape[1])
    v /= np.linalg.norm(v)
    for _ in range(iters):
        w = A.T @ (A @ v)
        size = np.linalg.norm(w)
        if size == 0:
            break
        v = w / size
    u = A @ v
    s = np.linalg.norm(u)
    return (u / s if s > 0 else np.eye(A.shape[0])[0]), s, v


def components(A, k):
    """The first k triplets: find one, subtract s * u vᵀ, repeat. Don't modify A. Return U (n, k), S (k,), V (m, k)."""
    rest, found = A.astype(float).copy(), []
    for _ in range(k):
        u, s, v = top_component(rest)
        rest -= s * np.outer(u, v)
        found.append((u, s, v))
    U, S, V = zip(*found)
    return np.array(U).T, np.array(S), np.array(V).T


def rank_for_energy(singular_values, share):
    """Smallest number of components holding at least `share` of the sum of squared singular values."""
    energy = np.cumsum(np.sort(np.asarray(singular_values, float))[::-1] ** 2)
    return int(np.searchsorted(energy, share * energy[-1] * (1 - 1e-12)) + 1)
