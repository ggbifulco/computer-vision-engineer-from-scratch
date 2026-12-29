"""Drift: noticing that the world has changed

A model does not break: it gets old. Customers change, prices rise, fraudsters learn. You build a system that notices in time, without waking you up every night for nothing.
https://futureintelligence.space/academy/paths/computer-vision-engineer/drift-monitoring
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
rng = np.random.default_rng(0)

def world(n, age=0.0, risk=0.0, sign=1):                   # two features and one answer
    X = rng.normal([age, 0], 1, (n, 2))
    p = 1 / (1 + np.exp(-(1.5 * sign * X[:, 0] + X[:, 1] + risk)))
    return X, (rng.random(n) < p).astype(int)

X, y = world(8000)
model = HistGradientBoostingClassifier(max_iter=60, random_state=0).fit(X, y)
worlds = {"same as before": {}, "older customers": {"age": 1.5}, "more frauds": {"risk": 1.5},
          "rules reversed": {"sign": -1}}
for name, change in worlds.items():
    Xn, yn = world(4000, **change)
    print(f"{name:15s} age {Xn[:, 0].mean():+.1f}   frauds {yn.mean():.0%}   "
          f"accuracy {model.score(Xn, yn):.0%}")

def shares(values, edges):                                 # how many values fall into each bin
    return np.histogram(values, np.r_[-np.inf, edges, np.inf])[0] / len(values)

def psi(reference, new, bins=10):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1])
    p, q = (np.clip(shares(v, edges), 1e-4, None) for v in (reference, new))
    return ((q - p) * np.log(q / p)).sum()

reference = rng.normal(0, 1, 20_000)
quarters = np.quantile(reference, [0.25, 0.5, 0.75])
print("shares:", shares(rng.normal(0.5, 1, 20_000), quarters).round(2))
for shift in (0, 0.1, 0.3, 0.5, 1.0):
    print(f"moved by {shift:.1f}: PSI {psi(reference, rng.normal(shift, 1, 20_000)):.3f}")

from scipy.stats import ks_2samp

print("   rows   p-value    gap    PSI")
for n in (500, 5000, 200_000):                             # the same tiny change, 0.03
    a, b = rng.normal(0, 1, n), rng.normal(0.03, 1, n)
    test = ks_2samp(a, b)
    print(f"{n:7d}   {test.pvalue:.0e}  {test.statistic:.3f}  {psi(a, b):.3f}")

days, features = 60, 50                                    # nothing changes for two months
quiet = np.array([[psi(reference[:2000], rng.normal(0, 1, 300)) for _ in range(features)]
                  for _ in range(days)])
print(f"PSI of features that did not change: {quiet.mean():.3f}, highest {quiet.max():.3f}")

def alarms(values, limit, in_a_row):                       # one alarm when the streak is complete
    streak, total = np.zeros(values.shape[1], int), 0
    for day in values:
        streak = np.where(day > limit, streak + 1, 0)
        total += (streak == in_a_row).sum()
    return total

for limit, in_a_row in ((0.05, 1), (0.05, 3), (0.1, 1), (0.1, 3)):
    print(f"limit {limit}, {in_a_row} days in a row: {alarms(quiet, limit, in_a_row)} false alarms")

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

def pair(n, link):                                         # two features that move together
    a = rng.normal(size=n)
    return np.c_[a, link * a + np.sqrt(1 - link ** 2) * rng.normal(size=n)]

def can_tell(old, new):                                    # a model that guesses "old or new?"
    X, y = np.vstack([old, new]), np.r_[np.zeros(len(old)), np.ones(len(new))]
    guess = HistGradientBoostingClassifier(max_iter=50, random_state=0)
    p = cross_val_predict(guess, X, y, cv=3, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)

old = pair(3000, 0.9)
for name, new in {"nothing changed": pair(3000, 0.9), "link reversed": pair(3000, -0.9)}.items():
    print(f"{name:15s} PSI {psi(old[:, 0], new[:, 0]):.2f} and {psi(old[:, 1], new[:, 1]):.2f}, "
          f"old or new? AUC {can_tell(old, new):.2f}")

from sklearn.linear_model import LogisticRegression

calm = LogisticRegression().fit(X, y)                      # its probabilities are reliable
print("                 expected   real")
for name, change in worlds.items():
    Xn, yn = world(4000, **change)
    p = calm.predict_proba(Xn)[:, 1]
    expected = np.maximum(p, 1 - p).mean()                 # no answers needed
    print(f"{name:15s}  {expected:7.0%}  {calm.score(Xn, yn):6.0%}")

Xt, yt = world(4000, sign=-1)                              # the rules changed a month ago
for name, (Xs, ys) in {"no retraining": (X, y), "only the last 300": world(300, sign=-1),
                       "only the last 3000": world(3000, sign=-1)}.items():
    m = LogisticRegression().fit(Xs, ys)
    print(f"{name:20s} accuracy {m.score(Xt, yt):.0%}")
new = world(300, sign=-1)
m = LogisticRegression().fit(np.vstack([X, new[0]]), np.r_[y, new[1]])
print(f"{'all, old and new':20s} accuracy {m.score(Xt, yt):.0%}")
