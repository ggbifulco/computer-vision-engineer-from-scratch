"""Tracking: the same car, frame after frame

Predict, match, update: a multi-object tracker from scratch.
https://futureintelligence.space/academy/paths/computer-vision-engineer/tracking
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

class Kalman:
    """State: centre x, y, velocity vx, vy. Width and height are smoothed separately."""
    F = np.eye(4); F[0, 2] = F[1, 3] = 1
    H = np.eye(2, 4)
    def __init__(self, box, q=0.05, r=4.0):
        self.x = np.r_[(box[:2] + box[2:]) / 2, 0, 0]; self.wh = box[2:] - box[:2]
        self.P = np.diag([r, r, 100, 100.0]); self.Q, self.R = q * np.eye(4), r * np.eye(2)
    def predict(self):
        self.x = self.F @ self.x; self.P = self.F @ self.P @ self.F.T + self.Q
    def update(self, box):
        z = (box[:2] + box[2:]) / 2
        K = self.P @ self.H.T @ np.linalg.inv(self.H @ self.P @ self.H.T + self.R)   # how much to trust z
        self.x = self.x + K @ (z - self.H @ self.x); self.P = (np.eye(4) - K @ self.H) @ self.P
        self.wh = 0.8 * self.wh + 0.2 * (box[2:] - box[:2])
    @property
    def box(self): return np.r_[self.x[:2] - self.wh / 2, self.x[:2] + self.wh / 2]

def iou(a, b):
    tl, br = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    i = np.clip(br - tl, 0, None).prod(-1); s = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return i / (s(a)[:, None] + s(b)[None] - i)

class Tracker:
    def __init__(self, motion=True, patience=15, confirm=3, min_iou=0.15):
        self.tracks, self.next, self.motion = [], 1, motion
        self.patience, self.confirm, self.min_iou = patience, confirm, min_iou
    def step(self, dets):
        for t in self.tracks:
            if self.motion: t["k"].predict()
            t["lost"] += 1
        matched = set()
        if self.tracks and len(dets):
            s = iou(np.stack([t["k"].box for t in self.tracks]), dets)
            for i, j in zip(*linear_sum_assignment(-s)):
                if s[i, j] < self.min_iou: continue
                t = self.tracks[i]; t["k"].update(dets[j]); t["lost"] = 0; t["hits"] += 1; matched.add(j)
        for j in set(range(len(dets))) - matched:
            self.tracks.append(dict(id=self.next, k=Kalman(dets[j]), lost=0, hits=1)); self.next += 1
        self.tracks = [t for t in self.tracks if t["lost"] <= (self.patience if t["hits"] >= self.confirm else 1)]
        return {t["id"]: t["k"].box for t in self.tracks if t["hits"] >= self.confirm}

def video(seed, n=80):
    rng = np.random.default_rng(seed)
    for f in range(n):
        gt = np.array([[20 + 4 * f, 50 + .5 * f], [340 - 4 * f, 80]])          # they cross in the middle
        gt = np.c_[gt - 15, gt + 15].astype(float)
        seen = [b + rng.normal(0, 1.5, 4) for k, b in enumerate(gt) if rng.random() > .15 and not (k == 1 and 36 <= f < 44)]
        if rng.random() < .2: c = rng.uniform(0, 350, 2); seen.append(np.r_[c, c + 30])
        yield gt, np.array(seen).reshape(-1, 4)

for name, kw in {"nearest box, no memory": dict(motion=False, patience=1), "Kalman + patience": {}}.items():
    switches = covered = 0
    for seed in range(20):
        tr, last = Tracker(**kw), {}
        for gt, dets in video(seed):
            out = tr.step(dets)
            if not out: continue
            o = iou(gt, np.stack(list(out.values()))); ids = list(out)
            for k in range(2):
                if o[k].max() < .3: continue
                now = ids[o[k].argmax()]; covered += 1
                switches += k in last and last[k] != now; last[k] = now
    print(f"{name:24s} identity switches per video {switches / 20:.1f}, objects covered {covered / (20 * 160):.0%}")
