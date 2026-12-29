"""MLOps: keeping a model alive for years

Putting a model online is the beginning. You build the complete cycle in miniature: versions of data and models, rules for retraining, promotion, rollback and the way back from an answer to the data.
https://futureintelligence.space/academy/paths/computer-vision-engineer/mlops
"""
import hashlib
import json

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

def stamp(*things):
    """A short code that changes if even one byte changes"""
    h = hashlib.sha256()
    for t in things:
        is_photo = isinstance(t, np.ndarray)
        h.update(t.tobytes() if is_photo else json.dumps(t, sort_keys=True).encode())
    return h.hexdigest()[:8]

X, y = load_digits(return_X_y=True)
X = X / 16                                                       # 8 x 8 photos of digits
photos = {f"img_{i:04}.png": (X[i], int(y[i])) for i in range(len(X))}

def snapshot(photos):
    """The version of a dataset: one stamp per photo with its label, and one for the whole list"""
    files = {name: stamp(x, label) for name, (x, label) in photos.items()}
    return {"version": stamp(files), "files": files}

def changes(old, new):
    a, b = old["files"], new["files"]
    return {"added": len(b.keys() - a.keys()), "removed": len(a.keys() - b.keys()),
            "modified": sorted(k for k in a.keys() & b.keys() if a[k] != b[k])}

january = snapshot({k: v for k, v in photos.items() if k < "img_0600"})
fixed = {k: v for k, v in photos.items() if k < "img_0800"}
fixed["img_0123.png"] = (fixed["img_0123.png"][0], 9)            # someone corrects a label
february = snapshot(fixed)
print("january ", january["version"], len(january["files"]), "photos")
print("february", february["version"], len(february["files"]), "photos", changes(january, february))

def train(photos, C=0.1, seed=0):
    names = sorted(photos)                                       # always in the same order
    x, t = np.stack([photos[n][0] for n in names]), np.array([photos[n][1] for n in names])
    model = LogisticRegression(C=C, max_iter=500, random_state=seed).fit(x, t)
    recipe = {"data": snapshot(photos)["version"], "code": "a41f9c",
              "settings": {"C": C, "seed": seed}}
    return model, recipe | {"recipe": stamp(recipe), "weights": stamp(model.coef_.round(6))}

first = {k: v for k, v in photos.items() if k < "img_0600"}
for name, card in (("monday ", train(first)[1]), ("tuesday", train(first)[1]),
                   ("other C", train(first, C=1)[1])):
    print(name, {k: card[k] for k in ("data", "recipe", "weights")})

rng = np.random.default_rng(0)
LAST = 24                                                        # months of life of the product

def camera(month, n=300):
    """Photos of that month: the light gets weaker and a stain grows on the right of the lens"""
    i = rng.choice(len(X), n, replace=False)
    stain = np.tile(np.linspace(0, 1, 8) ** 2, 8) * 0.05 * month
    return X[i] * (1 - 0.02 * month) + stain + rng.normal(0, 0.1, (n, 64)), y[i]

def score(model, month):
    x, t = camera(month, 1000)
    return model.score(x, t)

start = LogisticRegression(C=0.1, max_iter=500).fit(*camera(0, 1000))
by_month = {m: f"{score(start, m):.0%}" for m in (0, 6, 12, 18, 24)}
print("never touched again, right answers by month:", by_month)

def life(when):
    """Two years with a rule for retraining. Every training costs 1,000 photos to label"""
    model, seen, done, last = start, [], [], 0
    base = start.predict_proba(camera(0)[0]).max(1).mean()       # average confidence when new
    for month in range(1, LAST + 1):
        x, t = camera(month)
        seen.append(model.score(x, t))
        sure = model.predict_proba(x).max(1).mean()              # no labels needed to know this
        if when(month, last, base - sure):
            model = LogisticRegression(C=0.1, max_iter=500).fit(*camera(month, 1000))
            base = model.predict_proba(camera(month)[0]).max(1).mean()
            last = month; done.append(month)
    return np.mean(seen), min(seen), done

rules = {"never": lambda month, last, drop: False,
         "every month": lambda month, last, drop: True,
         "every 6 months": lambda month, last, drop: month - last >= 6,
         "when confidence drops": lambda month, last, drop: drop > 0.08}
two_years = {name: life(rule) for name, rule in rules.items()}
for name, (average, worst, done) in two_years.items():
    print(f"{name:<22} average {average:.1%}, worst month {worst:.0%},",
          f"photos to label {1000 * len(done):,}")

class Registry:
    """Numbered models with their card. Two names move: champion is the one in use"""
    def __init__(self): self.models, self.names, self.diary = {}, {}, []
    def add(self, model, card):
        n = len(self.models) + 1
        self.models[n] = (model, card)
        return n
    def point(self, name, n, why):
        self.diary.append((name, self.names.get(name), n, why))
        self.names[name] = n
    def back(self, name="champion"):
        old = next(before for who, before, _, _ in reversed(self.diary) if who == name)
        self.point(name, old, "rollback")
    def get(self, name="champion"): return self.models[self.names[name]]

def cycle(reg, photos, exam, why):
    """Train, examine, decide: the whole chain, with nobody typing commands"""
    n = reg.add(*train(photos))
    x, t = exam
    new = reg.models[n][0].score(x, t)
    old = reg.get()[0].score(x, t) if "champion" in reg.names else 0
    if new > old + 0.01:
        reg.point("champion", n, why)
        return f"version {n}: {old:.1%} -> {new:.1%}, promoted"
    return f"version {n}: {old:.1%} -> {new:.1%}, refused"

def collect(month, n, prefix, spoiled=0.0):
    x, t = camera(month, n)
    t = np.where(rng.random(n) < spoiled, (t + 1) % 10, t)       # labels written wrong
    return {f"{prefix}_{i:04}.png": (x[i], int(t[i])) for i in range(n)}

reg, data = Registry(), collect(0, 800, "m00")
print(cycle(reg, data, camera(0, 1000), "first release"))
exam = camera(12, 1000)
broken = data | collect(12, 800, "m12", spoiled=0.7)
print(cycle(reg, broken, exam, "one year later"))
data = data | collect(12, 800, "m12")
print(cycle(reg, data, exam, "one year later, labels checked"))
reg.back()
print("in use after the rollback:", reg.names, "|", len(reg.diary), "lines in the diary")

log = []
sets = {snapshot(d)["version"]: snapshot(d)["files"] for d in (broken, data)}
reg.point("champion", 3, "back to the good one")

def answer(x):
    model, card = reg.get()
    digit = int(model.predict([x])[0])
    out = {"id": len(log) + 1, "version": reg.names["champion"], "digit": digit}
    log.append(out | {"photo": stamp(x)})
    return out

print(answer(camera(12, 1)[0][0]))
card = reg.models[log[-1]["version"]][1]
print("backwards: answer 1 <- version", log[-1]["version"], "<- code", card["code"],
      "<- data", card["data"], f"({len(sets[card['data']])} photos)")
gone = "m12_0007.png"
print("forwards:", gone, "is inside versions",
      [n for n, (_, c) in reg.models.items() if gone in sets.get(c["data"], {})])

releases = [  # ready on day, online on day, broke something?, hours to fix it
    (0, 9, False, 0), (12, 30, True, 52), (40, 44, False, 0), (50, 51, False, 0),
    (55, 56, True, 1), (60, 60, False, 0), (63, 64, False, 0), (70, 70, False, 0)]
for name, part in (("first four", releases[:4]), ("last four ", releases[4:])):
    wait = np.median([b - a for a, b, _, _ in part])
    broke = [h for _, _, bad, h in part if bad]
    print(f"{name}: one every {(part[-1][1] - part[0][1]) / 3:.0f} days, waiting {wait:.1f} days,",
          f"broken {len(broke) / len(part):.0%}, back in {np.mean(broke):.0f} h")
