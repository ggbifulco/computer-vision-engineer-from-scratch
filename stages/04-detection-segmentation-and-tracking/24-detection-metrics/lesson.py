"""Measuring a detector: AP, mAP and what they hide

A detector can be wrong in five different ways. You compute AP with pen and paper, discover why the same model can be worth 0.93 or 0.34 and learn to choose with the numbers the customer needs.
https://futureintelligence.space/academy/paths/computer-vision-engineer/detection-metrics
"""
import numpy as np
rng = np.random.default_rng(0)

def iou(a, b):
    """Boxes x1, y1, x2, y2: (n, 4) and (m, 4) -> (n, m)"""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(-1)
    area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return shared / (area(a)[:, None] + area(b)[None] - shared)

real = np.array([[10, 10, 50, 50], [60, 10, 100, 50], [10, 60, 50, 100], [60, 60, 100, 100.]])
guess = np.array([[11, 10, 51, 50], [61, 12, 101, 52], [12, 11, 52, 51], [120, 80, 150, 110],
                  [10, 65, 50, 105], [75, 75, 115, 115.]])
score = np.array([0.95, 0.90, 0.80, 0.70, 0.60, 0.30])

def verdicts(guess, score, real, limit=0.5):
    """True for each guess that finds an object nobody has found yet, best confidence first"""
    taken, right = np.zeros(len(real), bool), []
    for i in np.argsort(-score, kind="stable"):
        overlap = np.where(taken, -1, iou(guess[i][None], real)[0])
        best = overlap.argmax()
        right.append(overlap[best] >= limit)
        if right[-1]:
            taken[best] = True                                   # an object counts only once
    return np.array(right, bool)

right = verdicts(guess, score, real)
for n, (s, ok) in enumerate(zip(score, right), 1):
    hits = right[:n].sum()
    print(f"{s:.2f} {'right' if ok else 'wrong':<6}",
          f"precision {hits}/{n} = {hits / n:.2f} | recall {hits}/4 = {hits / 4:.2f}")

def average_precision(right, total):
    """Area under the precision-recall curve; `right` is ordered by confidence"""
    hits = np.cumsum(right)
    recall, precision = hits / total, hits / np.arange(1, len(right) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]     # the best from here onwards
    return (np.diff(recall, prepend=0) * precision).sum()

print(f"AP of the example: {average_precision(right, 4):.3f}")

def boxes(n, small=30, large=80):
    c, side = rng.uniform(50, 450, (n, 2)), rng.uniform(small, large, (n, 2))
    return np.c_[c - side / 2, c + side / 2]

truth = [boxes(5) for _ in range(200)]                           # 200 photos, 5 objects each

def detector(misses, wobble):
    """A made-up detector: how many objects it misses, how imprecise its boxes are"""
    out = []
    for real in truth:
        seen = real[rng.random(len(real)) > misses]
        found = seen + rng.normal(0, wobble, seen.shape)
        lost = boxes(1)                                          # one false alarm per photo
        out.append((np.r_[found, lost],
                    np.r_[rng.uniform(0.4, 1, len(found)), rng.uniform(0, 0.7, 1)]))
    return out

def evaluate(guesses, limit, truth=truth):
    """AP over the whole dataset: matches are photo by photo, the ranking is for all together"""
    score, right = [], []
    for (g, s), real in zip(guesses, truth):
        score.append(np.sort(s)[::-1])
        right.append(verdicts(g, s, real, limit))
    order = np.argsort(-np.concatenate(score), kind="stable")
    return average_precision(np.concatenate(right)[order], sum(map(len, truth)))

LIMITS = np.arange(0.5, 1.0, 0.05)
careful, sloppy = detector(0.30, 0.8), detector(0.03, 4.5)
for name, d in (("misses 30%, exact boxes", careful), ("misses 3%, rough boxes ", sloppy)):
    ap = [evaluate(d, limit) for limit in LIMITS]
    print(f"{name} | AP50 {ap[0]:.2f} | AP75 {ap[5]:.2f} | AP50-95 {np.mean(ap):.2f}")

twice = [(np.r_[g, g + 0.5], np.r_[s, s - 0.001]) for g, s in sloppy]
cut = [(g[s > 0.6], s[s > 0.6]) for g, s in sloppy]
print(f"as it is:                 {evaluate(sloppy, 0.5):.2f}")
print(f"every box proposed twice: {evaluate(twice, 0.5):.2f}")
print(f"cut at confidence 0.6:     {evaluate(cut, 0.5):.2f}")

def in_use(guesses, threshold, truth=truth):
    """What the customer will see, once a threshold is chosen"""
    hits = false = 0
    for (g, s), real in zip(guesses, truth):
        ok = verdicts(g[s > threshold], s[s > threshold], real)
        hits, false = hits + ok.sum(), false + (~ok).sum()
    return hits / sum(map(len, truth)), hits / (hits + false), false

print("threshold   recall   precision   false alarms")
for threshold in (0.2, 0.4, 0.5, 0.6, 0.7):
    r, p, false = in_use(sloppy, threshold)
    print(f"{threshold:>9} {r:>8.0%} {p:>11.0%} {false:>14}")

truth_small = [boxes(5, 8, 16) for _ in range(200)]              # the same scenes, seen from far
def shaky(truth, wobble):
    return [(r + rng.normal(0, wobble, r.shape), rng.uniform(0.4, 1, len(r))) for r in truth]

for name, t in (("large objects", truth), ("small objects", truth_small)):
    print(f"{name}: boxes off by 2 pixels, AP50 {evaluate(shaky(t, 2), 0.5, t):.2f}",
          f"| AP75 {evaluate(shaky(t, 2), 0.75, t):.2f}")
