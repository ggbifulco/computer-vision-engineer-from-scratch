"""Data for computer vision: collecting, labelling, checking

Two people look at the same scratch and give different answers. You learn to write clear rules, find wrong labels, choose which photos to label and prepare a test you can trust.
https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-data
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsClassifier

rng = np.random.default_rng(0)
length = rng.exponential(4, 300) + 0.5                           # 300 marks on metal, in mm

def person(limit, eye):
    """Says "scratch" above their own limit; `eye` is how badly they judge the length"""
    return length + rng.normal(0, eye, len(length)) > limit

def kappa(a, b):
    """Agreement, once the agreement that chance would give is removed"""
    seen = (a == b).mean()
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (seen - chance) / (1 - chance)

anna, luca = person(4, 1.5), person(9, 1.5)                      # "mark the scratches"
print(f"no rule:   same answer {(anna == luca).mean():.0%}, kappa {kappa(anna, luca):.2f}")
anna, luca = person(6, 0.4), person(6, 0.4)                      # "over 6 mm, use the ruler"
print(f"with rule: same answer {(anna == luca).mean():.0%}, kappa {kappa(anna, luca):.2f}")
lazy = np.zeros(300, bool)                                       # always "no scratch"
rare = length > 13
print(f"rare scratches, lazy person: same answer {(rare == lazy).mean():.0%},",
      f"kappa {abs(kappa(rare, lazy)):.2f}")

X, y = load_digits(return_X_y=True)                              # real handwritten digits, 8 x 8
order = rng.permutation(len(X))
X, y = X[order] / 16, y[order]
Xa, ya, Xb, yb = X[:1200], y[:1200], X[1200:], y[1200:]

def night(photos):
    """Dim, grainy photos of the same digits"""
    return photos * 0.25 + rng.normal(0, 0.06, photos.shape)

def fit(X, y):
    return LogisticRegression(max_iter=2000).fit(X, y)

Xb_night = night(Xb)
for dark in (0, 60, 300, 600):
    mix = np.r_[night(Xa[:dark]), Xa[dark:]]                     # always 1,200 photos in all
    m = fit(mix, ya)
    print(f"{dark:>3} night photos of 1,200 | day {m.score(Xb, yb):.1%}",
          f"| night {m.score(Xb_night, yb):.1%}")

wrong = rng.choice(1200, 120, replace=False)                     # one label in ten is wrong
noisy = ya.copy()
noisy[wrong] = (ya[wrong] + rng.integers(1, 10, 120)) % 10

print(f"clean labels {fit(Xa, ya).score(Xb, yb):.1%}",
      f"| with errors {fit(Xa, noisy).score(Xb, yb):.1%}")
model = LogisticRegression(max_iter=2000)
p = cross_val_predict(model, Xa, noisy, cv=5, method="predict_proba")
doubt = p[np.arange(1200), noisy]                                # how plausible is the label given?
suspects = doubt.argsort()                                       # least plausible first
for look in (60, 120, 240):
    print(f"checking {look:>3}: {np.isin(suspects[:look], wrong).sum():>3} errors found,",
          f"at random about {look // 10}")
fixed = noisy.copy()
fixed[suspects[:240]] = ya[suspects[:240]]                       # a person corrects them
print(f"after correcting: {fit(Xa, fixed).score(Xb, yb):.1%}")

def grow(choose, seed, start=20, batch=20, rounds=9):
    """Label 20 photos at a time; `choose` decides which"""
    r = np.random.default_rng(seed)
    have = list(r.choice(1200, start, replace=False))
    marks = []
    for _ in range(rounds):
        m = fit(Xa[have], ya[have])
        marks.append(m.score(Xb, yb))
        rest = np.setdiff1d(np.arange(1200), have)
        have += list(choose(m, rest, r, batch))
    return marks

def at_random(m, rest, r, n):
    return r.choice(rest, n, replace=False)

def most_doubtful(m, rest, r, n):
    top = np.sort(m.predict_proba(Xa[rest]), axis=1)
    margin = top[:, -1] - top[:, -2]                             # first answer minus second
    near = rest[margin.argsort()[:4 * n]]
    return r.choice(near, n, replace=False)                      # some chance, for variety

curves = {f.__name__: np.mean([grow(f, s) for s in range(8)], 0)
          for f in (at_random, most_doubtful)}
for i in (0, 2, 4, 8):
    print(f"{20 + 20 * i:>3} labels | " + " | ".join(f"{k} {v[i]:.1%}" for k, v in curves.items()))

def frames(photo, n=10):
    """Ten frames of one video: almost the same photo, ten times"""
    return photo + rng.normal(0, 0.03, (n, 64))

videos = np.concatenate([frames(p) for p in X[:300]])            # 300 short videos
label, video = np.repeat(y[:300], 10), np.repeat(np.arange(300), 10)

def test_with(in_test):
    m = KNeighborsClassifier(1).fit(videos[~in_test], label[~in_test])
    return m.score(videos[in_test], label[in_test])

print(f"split by frame: {test_with(rng.random(3000) < 0.2):.1%}")
print(f"split by video: {test_with(np.isin(video, rng.choice(300, 60, replace=False))):.1%}")

def interval(right, n):
    """95% interval for the true accuracy (Wilson)"""
    z, p = 1.96, right / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half

for n in (20, 100, 1000):
    low, high = interval(0.9 * n, n)
    print(f"90% right on {n:>4} photos: the truth is between {low:.0%} and {high:.0%}")
