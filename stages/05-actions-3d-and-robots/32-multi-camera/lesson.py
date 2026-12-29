"""Many cameras, a single scene

Four cameras watch the same hall and count 29 people. There are 8. You learn to batch the streams, to align the clocks, to bring everything onto a single map and to recognise who goes from one hall to another.
https://futureintelligence.space/academy/paths/computer-vision-engineer/multi-camera
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

def serve(cameras, size, wait, fps=15, seconds=20, seed=0):
    """A batch leaves when it has `size` frames or when the oldest one waited `wait` ms"""
    rng = np.random.default_rng(seed); gap = 1000 / fps
    arrive = np.sort(np.concatenate([rng.uniform(0, gap) + gap * np.arange(seconds * fps)
                                     for _ in range(cameras)]))
    free = busy = 0.0; delays = []; i = 0
    while i < len(arrive):
        start = max(free, min(arrive[min(i + size, len(arrive)) - 1], arrive[i] + wait))
        n = min(size, np.searchsorted(arrive, start, "right") - i); cost = 4 + 1.1 * n    # ms
        free = start + cost; busy += cost; delays += list(free - arrive[i:i + n]); i += n
    return busy / arrive[-1], np.percentile(delays, 95)

for size in (1, 4, 8, 16):
    load, slow = serve(16, size, 30)
    print(f"batch up to {size:2}: GPU busy {load:4.0%}, 95% ready within {slow:,.0f} ms")

class Camera:
    """A pinhole camera on a wall, looking down at the floor"""
    def __init__(self, x, y, turn, tilt=35, height=4, f=1100):
        a, b = np.radians(turn), np.radians(tilt)
        ahead = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), -np.sin(b)])
        right = np.array([np.sin(a), -np.cos(a), 0]); down = np.cross(ahead, right)
        self.R = np.stack([right, down, ahead]); self.at = np.array([x, y, height]); self.f = f
        self.clock = 0.0                                         # seconds of error
    def shoot(self, floor):
        """Points on the floor, in metres -> pixels, and whether they fall in the picture"""
        q = (np.c_[floor, np.zeros(len(floor))] - self.at) @ self.R.T
        uv = self.f * q[:, :2] / q[:, 2:] + (960, 540)
        return uv, (q[:, 2] > 1) & (uv > 0).all(1) & (uv < (1920, 1080)).all(1)

def homography(a, b):
    """The 3x3 table that sends points a to points b (at least four pairs)"""
    rows = [r for (x, y), (u, v) in zip(a, b) for r in
            ([x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v])]
    return np.linalg.svd(np.array(rows, float))[2][-1].reshape(3, 3)

def apply(H, pts): q = np.c_[pts, np.ones(len(pts))] @ H.T; return q[:, :2] / q[:, 2:]

rng = np.random.default_rng(0)
cams = {"A": Camera(0, 0, 45), "B": Camera(20, 0, 135),          # a hall of 20 x 14 metres
        "C": Camera(20, 14, 225), "D": Camera(0, 14, -45)}
grid = np.stack(np.meshgrid(np.linspace(1, 19, 10), np.linspace(1, 13, 7)), -1).reshape(-1, 2)
to_floor = {}
for name, c in cams.items():
    uv, seen = c.shoot(grid); marks = rng.permutation(np.flatnonzero(seen))[:8]  # tape marks
    to_floor[name] = homography(uv[marks] + rng.normal(0, 1, (8, 2)), grid[marks])
    back = apply(to_floor[name], uv[seen] + rng.normal(0, 3, uv[seen].shape))
    off = np.linalg.norm(back - grid[seen], axis=1)
    far = np.linalg.norm(grid[seen] - c.at[:2], axis=1) > 10
    print(f"camera {name}: sees {seen.mean():.0%} of the floor, "
          f"error {off[~far].mean():.2f} m near, {off[far].mean():.2f} m far")

class People:
    """People who walk along smooth paths, at about 1.3 metres a second"""
    def __init__(self, n=8, seed=1):
        r = np.random.default_rng(seed); self.c = r.uniform((5, 4), (15, 10), (n, 2))
        self.size = r.uniform(2, 4, (n, 2))
        self.turn = 1.3 / self.size.mean(1) * r.choice([-1, 1], n)
        self.start = r.uniform(0, 7, (n, 2)); self.look = r.normal(size=(n, 16))     # clothes
    def where(self, t):
        a = self.start + (self.turn * t)[:, None]
        return self.c + self.size * np.c_[np.cos(a[:, 0]), np.sin(a[:, 1])]

crowd = People()

def watch(name, t, rng, miss=0.1, blur=0.6):
    """What a camera reports: positions on the floor, looks, and who they are (only to check)"""
    c = cams[name]; uv, seen = c.shoot(crowd.where(t + c.clock)); seen &= rng.random(len(uv)) > miss
    who = np.flatnonzero(seen); uv = uv[who] + rng.normal(0, 3, (len(who), 2))
    return apply(to_floor[name], uv), crowd.look[who] + rng.normal(0, blur, (len(who), 16)), who

def distance(p, q): return np.linalg.norm(p[:, None] - q[None], axis=2)

cams["C"].clock = 0.7                                            # its clock is wrong, nobody knows
times = np.arange(0, 60, 0.2)
log = {c: [watch(c, t, rng) for t in times] for c in cams}

def gap(a, b, shift):
    """Average distance between the people of a and the closest ones of b, moved by some frames"""
    d = [distance(log[a][i][0], log[b][i + shift][0]).min(1).mean()
         for i in range(20, len(times) - 20) if len(log[a][i][0]) and len(log[b][i + shift][0])]
    return np.mean(d)

lag = {}
for name in "BCD":
    score = {k: gap("A", name, k) for k in range(-10, 11)}; k = min(score, key=score.get)
    lag[name] = k * 0.2
    print(f"camera {name}: best shift {lag[name]:+.1f} s, "
          f"distance {score[0]:.2f} m -> {score[k]:.2f} m")

def merge(seen, limit=1.0):
    """Joins the closest pairs first. Two detections of the same camera are never the same person"""
    pts = np.concatenate([s[0] for s in seen])
    cam = np.repeat(np.arange(len(seen)), [len(s[0]) for s in seen])
    group = np.arange(len(pts)); d = distance(pts, pts); i, j = np.triu_indices(len(pts), 1)
    for a, b in sorted(zip(i, j), key=lambda ab: d[ab]):
        if d[a, b] > limit: break
        x, y = group == group[a], group == group[b]
        if group[a] != group[b] and not set(cam[x]) & set(cam[y]): group[y] = group[a]
    keep = np.unique(group); look = np.concatenate([s[1] for s in seen])
    return (np.stack([pts[group == g].mean(0) for g in keep]),
            np.stack([look[group == g].mean(0) for g in keep]))

shift = {"A": 0} | {n: round(v / 0.2) for n, v in lag.items()}; steps = range(20, len(times) - 20)
def views(i, fix=True): return [log[c][i + fix * shift[c]] for c in cams]

count = {"adding the cameras up": [sum(len(v[0]) for v in views(i)) for i in steps],
         "one map, clocks wrong": [len(merge(views(i, False))[0]) for i in steps],
         "one map, clocks right": [len(merge(views(i))[0]) for i in steps]}
for name, v in count.items():
    right = np.mean(np.array(v) == 8); print(f"{name}: {np.mean(v):4.1f} people, right {right:.0%}")

def follow(use_look, limit=1.0, patience=25):
    """Tracks on one map. Every 20 seconds the network fails for 3. Counts identity changes"""
    tracks, last, swaps, new = [], {}, 0, 0
    for i in steps:
        pos, look = merge(views(i)) if i % 100 >= 15 else (np.empty((0, 2)), np.empty((0, 16)))
        cost = np.full((len(tracks), len(pos)), 99.0)
        for k, t in enumerate(tracks):
            t["age"] += 1; t["speed"] = t["speed"] * 0.95; t["pos"] = t["pos"] + t["speed"]
            near = np.linalg.norm(pos - t["pos"], axis=1); far = near > limit + 0.3 * (t["age"] - 1)
            cost[k] = near + (np.linalg.norm(look - t["look"], axis=1) if use_look else 0)
            cost[k][far] = 99
        used = set()
        for k, j in zip(*linear_sum_assignment(cost)):
            if cost[k, j] < 99:
                t = tracks[k]; used.add(j); miss = pos[j] - t["pos"]
                t["speed"] = t["speed"] + 0.3 * miss / t["age"]; t["pos"] = pos[j]; t["age"] = 0
                t["look"] = 0.9 * t["look"] + 0.1 * look[j]
        for j in set(range(len(pos))) - used:
            tracks.append(dict(pos=pos[j], speed=np.zeros(2), look=look[j], age=0, id=new))
            new += 1
        tracks = [t for t in tracks if t["age"] <= patience]
        if not len(pos): continue
        truth = crowd.where(times[i]); d = distance(truth, np.array([t["pos"] for t in tracks]))
        for person, k in zip(*linear_sum_assignment(d)):
            now = tracks[k]["id"]; swaps += last.get(person, now) != now and d[person, k] < 1
            if d[person, k] < 1: last[person] = now
    return swaps, new

for name, look in (("position only", False), ("position and clothes", True)):
    swaps, new = follow(look)
    print(f"{name:21}{swaps} identity changes, {new} tracks for 8 people")

def corridor(n=30, seed=2, blur=1.6):
    """People leave a hall and enter another one 40 metres away, where no camera looks in between"""
    r = np.random.default_rng(seed); out = np.sort(r.uniform(0, 240, n)); walk = r.normal(31, 4, n)
    look = r.normal(size=(n, 16)); mixed = r.permutation(n)      # the order in which they arrive
    see = lambda: look + r.normal(0, blur, look.shape)
    return out, see(), (out + walk)[mixed], see()[mixed], mixed

def match(use_look, use_time, seed):
    out, a, into, b, truth = corridor(seed=seed); cost = np.zeros((len(out), len(into)))
    if use_look: cost += distance(a, b) ** 2 / (4 * 1.6**2)      # how unlikely are these clothes
    if use_time:
        trip = into[None] - out[:, None]; cost += (trip - 31) ** 2 / (2 * 4**2)      # and this walk
        cost[trip <= 0] = 1e4
    i, j = linear_sum_assignment(cost); return (truth[j] == i).mean()

for name, look, clock in (("clothes only", 1, 0), ("walking time only", 0, 1), ("both", 1, 1)):
    print(f"{name:18}{np.mean([match(look, clock, s) for s in range(40)]):.0%} recognised")

def health(moved=None):
    """How far the people of each camera are from those the others see. No labels needed"""
    r = np.random.default_rng(5); out = {}
    if moved: cams[moved].at = cams[moved].at + (0, 0, -0.4)     # hit by a ladder: 40 cm lower
    shots = {c: [watch(c, t, r)[0] for t in np.arange(0, 20, 0.5)] for c in ("A", "B", "D")}
    if moved: cams[moved].at = cams[moved].at + (0, 0, 0.4)
    for c in shots:
        rest = [o for o in shots if o != c]
        out[c] = np.median(np.concatenate([distance(shots[c][k], shots[o][k]).min(1)
                                           for o in rest for k in range(40) if len(shots[c][k])]))
    return {c: f"{v:.2f} m" for c, v in out.items()}

print("a normal day:        ", health()); print("someone hit camera B:", health("B"))
