"""Building an image dataset

Guidelines, annotator agreement, active learning and coverage.
https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-data
"""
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
