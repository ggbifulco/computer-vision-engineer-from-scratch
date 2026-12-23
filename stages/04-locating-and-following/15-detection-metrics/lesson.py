"""mAP without mystery

How detectors are scored, and why two equal mAPs can mean different things.
https://futureintelligence.space/academy/paths/computer-vision-engineer/detection-metrics
"""
import numpy as np
rng = np.random.default_rng(0)

def iou(a, b):
    tl, br = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(-1); area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter)

def average_precision(dets, gts, thr):
    """dets: (image, score, box) list; gts: {image: boxes}"""
    used = {k: np.zeros(len(v), bool) for k, v in gts.items()}
    tp = []
    for img, score, box in sorted(dets, key=lambda d: -d[1]):
        o = np.where(used[img], -1, iou(box[None], gts[img])[0])    # matched objects are off the table
        j = o.argmax(); hit = o[j] >= thr
        if hit: used[img][j] = True
        tp.append(hit)
    tp = np.cumsum(tp); recall = tp / sum(map(len, gts.values())); precision = tp / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]        # envelope: best precision at this recall or more
    return float((np.diff(recall, prepend=0) * precision).sum())

def boxes(n): c, s = rng.uniform(50, 450, (n, 2)), rng.uniform(30, 80, (n, 2)); return np.c_[c - s / 2, c + s / 2]
gts = {i: boxes(5) for i in range(100)}

def detector(miss, jitter):
    out = []
    for i, g in gts.items():
        for b in g:
            if rng.random() > miss: out.append((i, rng.uniform(.5, 1), b + rng.normal(0, jitter, 4)))
        for b in boxes(1): out.append((i, rng.uniform(0, .6), b))   # some low-confidence false alarms
    return out

thresholds = np.arange(0.5, 1.0, 0.05)
for name, d in {"misses 30%, tight": detector(.30, 0.8), "misses 3%, sloppy": detector(.03, 4.5)}.items():
    ap = [average_precision(d, gts, t) for t in thresholds]
    print(f"{name}: AP50 {ap[0]:.2f}  AP75 {ap[5]:.2f}  AP50-95 {np.mean(ap):.2f}")

g = gts[0]                                                          # each duplicate ranks right below its original
once = [(0, .9 - .1 * k, b) for k, b in enumerate(g)]; twice = once + [(0, s - .01, b + .5) for _, s, b in once]
print("no duplicates", average_precision(once, {0: g}, .5), " with duplicates", round(average_precision(twice, {0: g}, .5), 2))
