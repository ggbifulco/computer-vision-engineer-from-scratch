"""Tracking: following objects in a video

A detector sees each frame as if it were the first. You build a tracker that predicts where each person will be, recognises them after an occlusion and really counts who goes by.
https://futureintelligence.space/academy/paths/computer-vision-engineer/tracking
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

def iou(a, b):
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(-1)
    area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return shared / (area(a)[:, None] + area(b)[None] - shared)

def video(seed, frames=80):
    """Two people cross in a corridor: for each frame the real boxes and what the detector sees"""
    rng = np.random.default_rng(seed)
    for f in range(frames):
        centre = np.array([[20 + 4 * f, 50 + 0.5 * f], [340 - 4 * f, 80]])
        real = np.c_[centre - 15, centre + 15].astype(float)
        seen = [b + rng.normal(0, 1.5, 4) for k, b in enumerate(real)      # boxes shake
                if rng.random() > 0.15 and not (k == 1 and 36 <= f < 44)]  # misses, a pillar
        if rng.random() < 0.2:                                             # false alarms
            c = rng.uniform(0, 350, 2); seen.append(np.r_[c, c + 30])
        yield real, np.array(seen).reshape(-1, 4)

for f, (real, seen) in enumerate(video(0)):
    if f in (10, 38, 60): print(f"frame {f}: {len(real)} people, {len(seen)} boxes")

table = np.array([[0.60, 0.55],                                  # track A with boxes 1 and 2
                  [0.50, 0.05]])                                 # track B with boxes 1 and 2

free, greedy = {0, 1}, []
for track in range(2):                                           # each takes the best one left
    box = max(free, key=lambda b: table[track, b])
    free.remove(box); greedy.append((track, box))
best = np.transpose(linear_sum_assignment(-table)).tolist()
for name, pairs in (("one at a time", greedy), ("all together", best)):
    who = " ".join(f"{'AB'[t]}-{b + 1}" for t, b in pairs)
    print(f"{name:<14} {who} | total overlap {sum(table[t, b] for t, b in pairs):.2f}")

class Kalman:
    """Where is it, how fast is it going, and how sure am I of both"""
    def __init__(self, z, noise=4.0, change=0.05):
        self.x = np.array([z, 0.0])                              # position and speed
        self.P = np.diag([noise, 100.0])                         # doubt: the speed is unknown
        self.F = np.array([[1.0, 1.0], [0.0, 1.0]])              # new position = position + speed
        self.Q, self.noise = change * np.eye(2), noise

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q             # doubt grows

    def update(self, z):
        trust = self.P[:, 0] / (self.P[0, 0] + self.noise)       # between 0 and 1 for position
        self.x = self.x + trust * (z - self.x[0])
        self.P = self.P - np.outer(trust, self.P[0])             # doubt shrinks
        return trust[0]

rng, k = np.random.default_rng(3), None
for f in range(14):
    truth, z = 10 + 4 * f, 10 + 4 * f + rng.normal(0, 2)
    if k is None: k = Kalman(z); continue
    k.predict()
    if f in (8, 9, 10, 11):                                      # hidden behind a pillar
        print(f"frame {f:>2}: real {truth}, guess {k.x[0]:.1f} +/- {k.P[0, 0] ** 0.5:.1f}")
        continue
    trust = k.update(z)
    if f in (1, 3, 7, 12):
        print(f"frame {f:>2}: real {truth}, seen {z:5.1f}, estimate {k.x[0]:5.1f}",
              f"speed {k.x[1]:.1f}, trust in the box {trust:.0%}")

class Track:
    def __init__(self, id, box):
        self.id, self.lost, self.hits, self.size = id, 0, 1, box[2:] - box[:2]
        self.axes = [Kalman(c) for c in (box[:2] + box[2:]) / 2]     # one filter for x, one for y

    @property
    def box(self):
        c = np.array([k.x[0] for k in self.axes])
        return np.r_[c - self.size / 2, c + self.size / 2]

    def update(self, box):
        for k, c in zip(self.axes, (box[:2] + box[2:]) / 2): k.update(c)
        self.size = 0.8 * self.size + 0.2 * (box[2:] - box[:2])
        self.lost, self.hits = 0, self.hits + 1

class Tracker:
    def __init__(self, motion=True, patience=15, confirm=3, minimum=0.15):
        self.tracks, self.next = [], 1
        self.motion, self.patience, self.confirm, self.minimum = motion, patience, confirm, minimum

    def step(self, boxes):
        for t in self.tracks:                                    # 1. where should each one be?
            t.lost += 1
            if self.motion:
                for k in t.axes: k.predict()
        taken = set()
        if self.tracks and len(boxes):                           # 2. who is who?
            table = iou(np.stack([t.box for t in self.tracks]), boxes)
            for i, j in zip(*linear_sum_assignment(-table)):
                if table[i, j] >= self.minimum:
                    self.tracks[i].update(boxes[j]); taken.add(j)
        for j in set(range(len(boxes))) - taken:                 # 3. new ones and lost ones
            self.tracks.append(Track(self.next, boxes[j])); self.next += 1
        self.tracks = [t for t in self.tracks
                       if t.lost <= (self.patience if t.hits >= self.confirm else 1)]
        return {t.id: t.box for t in self.tracks if t.hits >= self.confirm}

tracker = Tracker()
for f, (real, seen) in enumerate(video(0)):
    out = tracker.step(seen)
    if f in (1, 2, 30, 42, 60): print(f"frame {f:>2}: {len(seen)} boxes, tracks {sorted(out)}")

def score(videos=20, **settings):
    changes = covered = 0
    for seed in range(videos):
        tracker, last = Tracker(**settings), {}
        for real, seen in video(seed):
            out = tracker.step(seen)
            if not out: continue
            table, who = iou(real, np.stack(list(out.values()))), list(out)
            for person in range(2):
                if table[person].max() < 0.3: continue
                now = who[table[person].argmax()]
                covered += 1
                changes += last.get(person, now) != now          # same person, another number
                last[person] = now
    return changes / videos, covered / (videos * 160)

for name, settings in (("no motion, no patience", dict(motion=False, patience=1)),
                       ("only patience", dict(motion=False)), ("motion and patience", {})):
    changes, covered = score(**settings)
    print(f"{name:<24} identity changes per video {changes:.1f} | people followed {covered:.0%}")

def entrances(line=180, **settings):
    """Count people in two ways: how many ids were given, how many tracks cross a line"""
    ids = crossings = 0
    for seed in range(20):
        tracker, side = Tracker(**settings), {}
        for _, seen in video(seed):
            for i, box in tracker.step(seen).items():
                x = (box[0] + box[2]) / 2
                if abs(x - line) < 5: continue                   # too close to say
                now = x > line
                crossings += side.get(i, now) != now
                side[i] = now
        ids += len(side)
    return ids, crossings

for name, settings in (("no motion, no patience", dict(motion=False, patience=1)),
                       ("motion and patience", {})):
    ids, crossings = entrances(**settings)
    print(f"{name:<24} real people 40 | ids given {ids} | line crossings {crossings}")
