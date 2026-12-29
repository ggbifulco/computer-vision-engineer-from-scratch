"""Experiments: tracking them and comparing them well

After thirty tries nobody remembers which was the best, or why. You build a logbook, learn to search for settings methodically and to tell a real improvement from a stroke of luck.
https://futureintelligence.space/academy/paths/computer-vision-engineer/experiment-tracking
"""
import json, sqlite3, subprocess
import numpy as np

db = sqlite3.connect(":memory:")                           # in a real project: a file, runs.db
db.execute("""CREATE TABLE runs (id INTEGER PRIMARY KEY, hypothesis TEXT, code TEXT,
              model TEXT, params TEXT, seed INTEGER, score REAL)""")

def code_version():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "not in git"

def track(hypothesis, model, params, seed, score):
    row = (hypothesis, code_version(), model, json.dumps(params, sort_keys=True), seed, score)
    db.execute("""INSERT INTO runs (hypothesis, code, model, params, seed, score)
                  VALUES (?,?,?,?,?,?)""", row)

track("just a try, to see if it writes", "none", {"depth": 3}, 0, 0.5)
print(db.execute("SELECT hypothesis, params, score FROM runs").fetchone())

from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

X, y = make_classification(3000, 20, n_informative=6, flip_y=0.1, random_state=0)
Xdev, Xte, ydev, yte = train_test_split(X, y, test_size=1000, random_state=0)
Xtr, Xva, ytr, yva = train_test_split(Xdev, ydev, test_size=500, random_state=1)

def boosting(params, seed=0, X=Xtr, y=ytr):
    model = HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **params)
    return model.fit(X, y)

print("learning rate   accuracy on validation")
for lr in (0.001, 0.01, 0.1, 1.0, 3.0):
    score = boosting({"learning_rate": lr, "max_iter": 60}).score(Xva, yva)
    track("which order of magnitude?", "boosting", {"learning_rate": lr}, 0, score)
    print(f"{lr:13g}   {score:.3f}")

rng = np.random.default_rng(0)
def quality(lr, useless): return -(np.log10(lr) + 1.3) ** 2   # only the first one matters

def grid(n):                                               # n x n values, evenly spaced
    return [(a, b) for a in np.logspace(-4, 0, n) for b in np.linspace(0, 1, n)]
def at_random(n):                                          # the same number of tries, at random
    return list(zip(10 ** rng.uniform(-4, 0, n * n), rng.uniform(0, 1, n * n)))

for n in (3, 4, 5):
    by_grid = max(quality(*p) for p in grid(n))
    by_chance = np.mean([max(quality(*p) for p in at_random(n)) for _ in range(2000)])
    print(f"{n * n:2d} tries: distance from the best, grid {-by_grid:.3f}, random {-by_chance:.3f}")
normal, logarithmic = rng.uniform(0.0001, 1, 10_000), 10 ** rng.uniform(-4, 0, 10_000)
print(f"tries below 0.01: {np.mean(normal < 0.01):.0%} on a normal scale, "
      f"{np.mean(logarithmic < 0.01):.0%} on a logarithmic one")

def draw():
    return {"learning_rate": round(float(10 ** rng.uniform(-2.5, 0)), 4),
            "max_leaf_nodes": int(rng.integers(4, 64)), "max_iter": 60}

for _ in range(25):
    params = draw()
    track("random search", "boosting", params, 0, boosting(params).score(Xva, yva))

print("the three best of 25:")
for score, params in db.execute("""SELECT score, params FROM runs
        WHERE hypothesis = 'random search' ORDER BY score DESC LIMIT 3"""):
    print(f"  {score:.3f}  {params}")
best = json.loads(db.execute("""SELECT params FROM runs WHERE hypothesis = 'random search'
                                ORDER BY score DESC""").fetchone()[0])
print(f"best on validation, measured on the test set: {boosting(best).score(Xte, yte):.3f}")

lucky = rng.binomial(500, 0.88, size=(2000, 200)) / 500    # 200 settings, all worth 88%
for tried in (1, 10, 50, 200):
    seen = lucky[:, :tried].max(1).mean()
    print(f"best of {tried:3d} identical settings: {seen:.1%} on validation")

from sklearn.ensemble import RandomForestClassifier

forest, boosted = [], []
for seed in range(10):                                     # ten different splits of the same data
    A, B, a, b = train_test_split(Xdev, ydev, test_size=0.3, random_state=seed)
    forest.append(RandomForestClassifier(100, random_state=seed).fit(A, a).score(B, b))
    boosted.append(boosting(best, seed, A, a).score(B, b))
    track("boosting beats the forest", "forest", {}, seed, forest[-1])
    track("boosting beats the forest", "boosting", best, seed, boosted[-1])
forest, boosted = np.array(forest), np.array(boosted)
gap = boosted - forest
margin = lambda s: 2.26 * s / np.sqrt(10)                  # 95%, with ten measurements
print("forest  ", forest.round(3))
print("boosting", boosted.round(3))
print(f"forest {forest.mean():.3f} ± {margin(forest.std(ddof=1)):.3f}, "
      f"boosting {boosted.mean():.3f} ± {margin(boosted.std(ddof=1)):.3f}")
print(f"difference {gap.mean():+.4f} ± {margin(gap.std(ddof=1)):.4f}, "
      f"boosting wins {(gap > 0).sum()} times out of 10")

candidates, trees, spent = [draw() for _ in range(27)], 10, 0
while len(candidates) > 1:                                 # a third goes on, with 3 times the trees
    scored = [(boosting(p | {"max_iter": trees}).score(Xva, yva), i, p)
              for i, p in enumerate(candidates)]
    spent += trees * len(candidates)
    print(f"{len(candidates):2d} settings with {trees:3d} trees, best {max(scored)[0]:.3f}")
    candidates = [p for _, _, p in sorted(scored, reverse=True)[:len(candidates) // 3]]
    trees *= 3
print(f"{spent} trees grown instead of {27 * 90}")
