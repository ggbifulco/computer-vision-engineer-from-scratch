[Computer Vision Engineer from scratch](../../../README.md) / [Locating and following](../README.md)

# Building an image dataset

Guidelines, annotator agreement, active learning and coverage.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/13-vision-data/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-data)

## Why you need it

In a vision project the architecture is chosen in an afternoon, the dataset takes months and decides the outcome. Fixing 200 wrong labels often pays more than moving to the fashionable model.

## How it works

1. **Define** each class with positive, negative and borderline examples. Is "scratch" a definition? From what length?
2. **Pilot** on 50 images with two people and measure agreement. Rewrite until it is good.
3. **Cover** real conditions: list the axes of variation (light, camera, place, season) and count examples in each cell.
4. **Iterate** with *active learning*: train, choose the most useful examples, label them, repeat.
5. **Clean**: examples where the model is confident and disagrees with the label are the first to recheck.

## Build it

Two experiments: finding wrong labels without looking at everything, and choosing what to label.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True); X = X / 16
p = rng.permutation(len(X)); X, y = X[p], y[p]

# 1. Label errors: corrupt 5%, then rank by how unlikely the given label looks out of fold
noisy = y.copy(); wrong = rng.choice(len(y), int(.05 * len(y)), replace=False)
noisy[wrong] = (y[wrong] + rng.integers(1, 10, len(wrong))) % 10
prob = cross_val_predict(LogisticRegression(max_iter=1000), X, noisy, cv=5, method="predict_proba")
suspects = prob[np.arange(len(y)), noisy].argsort()                 # lowest probability first
n = len(wrong)
print(f"{n} wrong labels among {len(y)}. Checking {2 * n} suspects finds {np.isin(suspects[:2 * n], wrong).sum()}; "
      f"checking {2 * n} at random finds about {2 * n * n // len(y)}")

# 2. Active learning: least-confident sampling versus random
pool, test = np.arange(1200), np.arange(1200, len(X))
def run(strategy, seed, start=20, batch=20, rounds=8):
    r = np.random.default_rng(seed); have = list(r.choice(pool, start, replace=False)); scores = []
    for _ in range(rounds):
        m = LogisticRegression(max_iter=1000).fit(X[have], y[have]); scores.append(m.score(X[test], y[test]))
        rest = np.setdiff1d(pool, have)
        if strategy == "uncertain":
            top2 = np.sort(m.predict_proba(X[rest]), 1)[:, -2:]
            near = (top2[:, 1] - top2[:, 0]).argsort()[:batch * 4]   # small margin = the model hesitates
            pick = rest[r.choice(near, batch, replace=False)]        # sample among them for diversity
        else: pick = r.choice(rest, batch, replace=False)
        have += list(pick)
    return scores
a, b = (np.mean([run(s, k) for k in range(8)], 0) for s in ("random", "uncertain"))
for i in (0, 3, 7): print(f"{20 + 20 * i:3d} labels: random {a[i]:.1%}  uncertain {b[i]:.1%}")

def kappa(u, v):                                                     # agreement beyond chance
    po = (u == v).mean(); pe = sum((u == c).mean() * (v == c).mean() for c in np.unique(np.r_[u, v]))
    return (po - pe) / (1 - pe)
first = rng.random(200) < .1; second = np.where(rng.random(200) < .08, ~first, first)
print(f"two annotators, rare defect: raw agreement {(first == second).mean():.0%}, kappa {kappa(first, second):.2f}")
```

Run it: `python learn.py run 13`. On a laptop CPU it prints (times will differ):

```text
89 wrong labels among 1797. Checking 178 suspects finds 89; checking 178 at random finds about 8
 20 labels: random 59.9%  uncertain 59.9%
 80 labels: random 86.4%  uncertain 88.5%
160 labels: random 91.5%  uncertain 94.8%
two annotators, rare defect: raw agreement 92%, kappa 0.70
```

## In production

Keep the dataset under version control (DVC, LakeFS or snapshotted tables) with a datasheet: origin, consent, licence, known limits. Faces and number plates are personal data: blur them or establish a legal basis before you begin. Synthetic data helps with rare or dangerous cases, but the test set must contain **only** real images.

## Where it breaks

- **Pre-annotations accepted without looking.** People tend to confirm the model's proposal and inherit its mistakes.
- **A thousand frames of one video.** They are worth ten different images.
- **A test set chosen by active learning.** It holds only hard cases and does not represent traffic.

## Exercise: Hunt the near-duplicates

Two frames a second apart, one in training and one in test, are a leak that no metric reveals. Compute a perceptual hash, group similar images even through chains, and split by group.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 13
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Write guidelines for an ambiguous task, such as "messy room", and have two people annotate 50 images. **Done when** kappa exceeds 0.7 after three revisions at most.

## Check your understanding

**1. Two annotators agree poorly. What do you do first?**

- **A.** Keep the faster one
- **B.** Rewrite the guidelines by discussing disagreements
- **C.** Train anyway

<details>
<summary>Answer</summary>

**B.** Disagreement usually signals an ambiguous definition, not laziness.

</details>

**2. You can label 500 more images. Which do you pick?**

- **A.** The first 500
- **B.** 500 at random only
- **C.** Uncertain and diverse ones, plus a random share

<details>
<summary>Answer</summary>

**C.** Uncertain ones teach more; the random share keeps measurement honest.

</details>

## Go deeper

- [Datasheets for Datasets](https://arxiv.org/abs/1803.09010)
- [CVAT: open source annotation tool](https://docs.cvat.ai/)
- [Confident Learning: Estimating Uncertainty in Dataset Labels](https://arxiv.org/abs/1911.00068)

---

[← 12. Transfer learning with little data](../../03-recognising/12-transfer-learning/README.md) &nbsp;·&nbsp; [14. Object detection: what and where →](../14-object-detection/README.md)
