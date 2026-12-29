"""Vectors, matrices and NumPy

How to turn things into numbers, how to measure how alike they are, and how to do millions of calculations in a few thousandths of a second.
https://futureintelligence.space/academy/paths/computer-vision-engineer/numpy-vectors
"""
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(v):
    return math.sqrt(dot(v, v))

def distance(a, b):
    return norm([x - y for x, y in zip(a, b)])

# ratings: action, romance, sci-fi, comedy
giulia, marco, sara = [5, 1, 4, 2], [4, 2, 5, 3], [1, 5, 2, 5]
print("giulia-marco", round(distance(giulia, marco), 2))
print("giulia-sara ", round(distance(giulia, sara), 2))

import numpy as np

ratings = np.array([giulia, marco, sara], dtype=float)
print("shape", ratings.shape)
print("average per person", ratings.mean(axis=1))
print("average per film  ", ratings.mean(axis=0).round(2))

g, m, s = ratings
cosine = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
print("dot", g @ m, "  distance", np.linalg.norm(g - m))
print("cosine giulia-marco", cosine(g, m).round(2), "  giulia-sara", cosine(g, s).round(2))

centred = ratings - ratings.mean(axis=1, keepdims=True)   # (3, 4) - (3, 1)
print(centred)

from time import perf_counter

rng = np.random.default_rng(0)
A = rng.normal(size=(500, 16))   # 500 points, 16 numbers each
B = rng.normal(size=(400, 16))   # 400 points, 16 numbers each

def dist_loop(A, B):
    out = np.empty((len(A), len(B)))
    for i in range(len(A)):
        for j in range(len(B)):
            out[i, j] = np.sqrt(((A[i] - B[j]) ** 2).sum())
    return out

start = perf_counter()
slow = dist_loop(A, B)
print("distances", slow.shape, f"  loop {perf_counter() - start:.3f} s")

def dist_vec(A, B):
    diff = A[:, None, :] - B[None, :, :]       # (500, 400, 16)
    return np.sqrt((diff ** 2).sum(axis=-1))   # (500, 400)

start = perf_counter()
fast = dist_vec(A, B)
print(f"vectorised {perf_counter() - start:.3f} s")
assert np.allclose(slow, fast)                 # same numbers, up to rounding

def predict(new, known, labels):
    closest = dist_vec(new, known).argmin(axis=1)
    return labels[closest]

known = np.concatenate([rng.normal(-1, 1, (200, 2)), rng.normal(1, 1, (200, 2))])
labels = np.repeat([0, 1], 200)
new = np.concatenate([rng.normal(-1, 1, (50, 2)), rng.normal(1, 1, (50, 2))])
truth = np.repeat([0, 1], 50)

guess = predict(new, known, labels)
print("correct:", (guess == truth).sum(), "out of", len(new))

X = ratings                      # (3, 4): 3 people, 4 ratings each
W = rng.normal(size=(4, 2))      # (4, 2): from 4 numbers to 2
b = np.array([0.5, -0.5])        # (2,): added to every row
Y = X @ W + b
print("from", X.shape, "to", Y.shape)
