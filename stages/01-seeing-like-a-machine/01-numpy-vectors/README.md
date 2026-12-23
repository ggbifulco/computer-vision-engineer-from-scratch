[Computer Vision Engineer from scratch](../../../README.md) / [Seeing like a machine](../README.md)

# Thinking in vectors with NumPy

Shapes, broadcasting and vectorised operations: the grammar everything else is written in.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/01-numpy-vectors/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/numpy-vectors)

## Why you need it

A model is a chain of operations on arrays. If you think "for each element, do…" you write slow code full of indices; if you think in shapes, an architecture reads like a sentence. Most bugs you will meet are not maths. They are one axis standing where another should be.

## How it works

Three ideas cover almost everything.

- **Shape as a contract.** `(batch, feature)` says what each axis means. Put it in comments: it is documentation you can check.
- **Broadcasting.** Shapes are compared right to left. Two dimensions are compatible when they are equal or one of them is 1; the 1 is repeated without copying memory.
- **Reductions.** `sum`, `mean`, `max` remove an axis. With `keepdims=True` the axis stays with size 1, ready for the next broadcast.

The trick worth remembering: inserting an axis of size 1 turns "compare every row of A with every row of B" into a single subtraction.

## Build it

We compute the distance between every pair of points in two ways, then use the result for a complete nearest-neighbour classifier.

```python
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
```

Run it: `python learn.py run 1`. On a laptop CPU it prints (times will differ):

```text
loop 0.594s   vectorised 0.017s
accuracy 0.86
```

## In production

The vectorised version allocates an `(n, m, d)` array: with 100,000 points per side it will not fit in memory. In production you use the identity `|a-b|² = |a|² + |b|² - 2a·b`, which needs a single matrix product, and you work in blocks. It is the same operation a vector database runs when you search for an embedding.

## Where it breaks

- **Silent broadcasting.** `(n,) - (n, 1)` yields `(n, n)` with no error. When a loss looks oddly flat, print the shapes.
- **View or copy.** A slice shares memory with the original: editing it edits the source. Indexing with a list copies instead.
- **Integer types.** Images arrive as `uint8`: `200 + 100` is 44. Convert to float before doing arithmetic.

## Exercise: Nearest neighbours without blowing up memory

The version with broadcasting builds an `(n, m, d)` array: with 5,000 points per side and 128 dimensions that is 25 GB. Use `|a-b|² = |a|² + |b|² - 2a·b` instead, then find the closest points without sorting everything.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 1
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Rewrite `dist_vec` using the identity above, never creating a three-dimensional array. **Done when** `np.allclose` confirms the same result and `n = m = 5000` runs in under 1 GB of memory. Watch for tiny negative values under the square root.

## Check your understanding

**1. A has shape (32, 1, 8) and B has shape (5, 8). What is the shape of A + B?**

- **A.** Error: incompatible shapes
- **B.** (32, 5, 8)
- **C.** (32, 8)

<details>
<summary>Answer</summary>

**B.** Align from the right: 8 matches 8, 1 stretches to 5, and B's missing axis becomes 32.

</details>

**2. Why is subtracting a mean of shape (n,) from an (n, d) matrix dangerous?**

- **A.** It is slow
- **B.** It loses precision
- **C.** When n = d it raises nothing but subtracts along the wrong axis

<details>
<summary>Answer</summary>

**C.** Broadcasting aligns (n,) with the last axis. keepdims=True makes the intent explicit.

</details>

## Go deeper

- [NumPy: Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [NumPy: the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html)

---

[2. What an image is to a machine →](../02-image-fundamentals/README.md)
