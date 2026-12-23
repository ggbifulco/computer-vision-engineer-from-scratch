"""Thinking in vectors with NumPy

Shapes, broadcasting and vectorised operations: the grammar everything else is written in.
https://futureintelligence.space/academy/paths/computer-vision-engineer/numpy-vectors
"""
import numpy as np
from time import perf_counter

rng = np.random.default_rng(0)
A = rng.normal(size=(500, 16))   # (n, d)
B = rng.normal(size=(400, 16))   # (m, d)

def dist_loop(A, B):
    out = np.empty((len(A), len(B)))
    for i in range(len(A)):
        for j in range(len(B)):
            out[i, j] = np.sqrt(((A[i] - B[j]) ** 2).sum())
    return out

def dist_vec(A, B):
    diff = A[:, None, :] - B[None, :, :]      # (n, 1, d) - (1, m, d) -> (n, m, d)
    return np.sqrt((diff ** 2).sum(axis=-1))  # (n, m)

t0 = perf_counter(); slow = dist_loop(A, B)
t1 = perf_counter(); fast = dist_vec(A, B)
t2 = perf_counter()
assert np.allclose(slow, fast)
print(f"loop {t1 - t0:.3f}s   vectorised {t2 - t1:.3f}s")

# 1-nearest-neighbour: two blobs, no training step at all
X = np.concatenate([rng.normal(-1, 1, (200, 2)), rng.normal(1, 1, (200, 2))])
y = np.repeat([0, 1], 200)
test = np.concatenate([rng.normal(-1, 1, (50, 2)), rng.normal(1, 1, (50, 2))])
truth = np.repeat([0, 1], 50)
pred = y[dist_vec(test, X).argmin(axis=1)]    # index of the closest training point
print("accuracy", (pred == truth).mean())
