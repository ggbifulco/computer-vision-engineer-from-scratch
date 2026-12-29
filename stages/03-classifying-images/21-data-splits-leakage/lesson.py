"""Splitting data and avoiding leakage

A model can score 100% in your tests and fail on its first day at work. You learn to split data honestly and to track down information that should not have been there.
https://futureintelligence.space/academy/paths/computer-vision-engineer/data-splits-leakage
"""
import numpy as np
rng = np.random.default_rng(0)

def nearest(Xtr, ytr, X):                                  # copy the most similar example
    d = ((X[:, None] - Xtr[None]) ** 2).sum(-1)
    return ytr[d.argmin(1)]

X = rng.normal(size=(400, 10))
y = rng.integers(0, 2, 400)                                # a coin flip: there is nothing to learn
tr, te = slice(0, 300), slice(300, 400)
print(f"right answers on known data {(nearest(X[tr], y[tr], X[tr]) == y[tr]).mean():.0%}")
print(f"right answers on new data   {(nearest(X[tr], y[tr], X[te]) == y[te]).mean():.0%}")

validation, test = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
guesses = rng.integers(0, 2, (500, 200))                   # 500 "models" that answer at random
on_validation = (guesses == validation).mean(1)
winner = on_validation.argmax()
print(f"the best of 500 on validation: {on_validation[winner]:.1%}")
print(f"the same model on the test:    {(rng.integers(0, 2, 200) == test).mean():.1%}")

people = np.repeat(np.arange(60), 10)                      # 60 patients, 10 scans each
body = rng.normal(size=(60, 20))                           # every patient has a recognisable body
scans = body[people] + 0.3 * rng.normal(size=(600, 20))

by_scan, by_patient = [], []
for _ in range(50):
    illness = rng.integers(0, 2, 60)[people]               # again a coin flip, one per patient
    new_scans = rng.random(600) < 0.25
    new_people = np.isin(people, rng.choice(60, 15, replace=False))
    for new, scores in ((new_scans, by_scan), (new_people, by_patient)):
        guess = nearest(scans[~new], illness[~new], scans[new])
        scores.append((guess == illness[new]).mean())
print(f"split by scan:    {np.mean(by_scan):.0%}")
print(f"split by patient: {np.mean(by_patient):.0%}")

days = np.arange(600)
demand = np.cumsum(rng.normal(size=600))                   # it wanders, a little every day

def error(train, test):                                    # predict with the closest known day
    closest = np.abs(days[test][:, None] - days[train][None]).argmin(1)
    return np.abs(demand[test] - demand[train][closest]).mean()

shuffled = rng.permutation(600)
print(f"random days:         average error {error(shuffled[:480], shuffled[480:]):.2f}")
print(f"the last 120 days:   average error {error(days[:480], days[480:]):.2f}")

def pick(X, y, k=20):                                      # the k columns most linked to the answer
    return np.abs((X - X.mean(0)).T @ (y - y.mean())).argsort()[-k:]

def cross_validate(X, y, choose_inside, folds=8):
    parts, all_data = np.array_split(rng.permutation(len(y)), folds), pick(X, y)
    scores = []
    for part in parts:                                     # each part is the exam once
        rest = np.setdiff1d(np.arange(len(y)), part)
        cols = pick(X[rest], y[rest]) if choose_inside else all_data
        guess = nearest(X[np.ix_(rest, cols)], y[rest], X[np.ix_(part, cols)])
        scores.append((guess == y[part]).mean())
    return np.mean(scores)

for name, inside in {"chosen on all the data": False, "chosen in each round  ": True}.items():
    scores = [cross_validate(rng.normal(size=(80, 3000)), rng.integers(0, 2, 80), inside)
              for _ in range(20)]
    print(f"columns {name}: {np.mean(scores):.0%}")

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

single, five = [], []
for _ in range(200):
    X = rng.normal(size=(300, 5))
    y = (X[:, 0] + rng.normal(size=300) > 0).astype(int)   # now there is something to learn
    single.append(LogisticRegression().fit(X[60:], y[60:]).score(X[:60], y[:60]))
    five.append(cross_val_score(LogisticRegression(), X, y, cv=5).mean())
print(f"one split:  average {np.mean(single):.3f}, typical swing {np.std(single):.3f}")
print(f"five folds: average {np.mean(five):.3f}, typical swing {np.std(five):.3f}")

n = 1000
left = (rng.random(n) < 0.2).astype(int)                   # did the customer leave?
table = {"months as a customer": rng.normal(24, 8, n) - 6 * left,
         "complaints": rng.poisson(1 + 1.2 * left),
         "days since closing form": np.where(left == 1, rng.integers(1, 30, n), 0),
         "favourite colour": rng.integers(0, 5, n)}

def separation(x, y):                                      # 0.5: useless alone, 1: perfect alone
    pairs = x[y == 1][:, None] - x[y == 0][None]
    auc = (pairs > 0).mean() + (pairs == 0).mean() / 2
    return max(auc, 1 - auc)

for name, column in table.items():
    s = separation(column, left)
    print(f"{name:24s} {s:.2f}" + ("   <- too good, ask when it is written" if s > 0.95 else ""))
