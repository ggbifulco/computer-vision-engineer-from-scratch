"""Depth and point clouds: seeing in three dimensions

A photo does not say how far away an object is. You work out distance from two photos, turn pixels into points in space and measure in litres the boxes of a warehouse.
https://futureintelligence.space/academy/paths/computer-vision-engineer/depth-3d
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
rng = np.random.default_rng(0)

f, BASE, H, W = 300, 0.10, 120, 160          # focal length in pixels, eyes 10 cm apart
cx, cy = W / 2, H / 2
v, u = np.mgrid[:H, :W]                                          # row and column of each pixel

def scene():
    """A wall 2 m away with two boxes in front of it: the true depth of each pixel"""
    z = np.full((H, W), 2.0)
    z[40:90, 25:65] = 1.2
    z[60:105, 95:140] = 1.5
    return z

z = scene()
shift = f * BASE / z                                             # how much each pixel moves
print("shift between the two eyes:", {float(d): round(f * BASE / d, 1) for d in (1.2, 1.5, 2.0)})

paint = ndimage.gaussian_filter(rng.normal(0, 1, (H, W + 40)), 0.8)      # full of small details
left = paint[:, 20:20 + W]
right = np.zeros((H, W))
for d in np.unique(shift):                                  # far things first, near ones on top
    r, c = np.nonzero(shift == d)
    to = np.round(c - d).astype(int); ok = to >= 0
    right[r[ok], to[ok]] = left[r[ok], c[ok]]
right += rng.normal(0, 0.03, (H, W))

def match(left, right, window=7, top=32):
    """For each pixel try every shift: keep the one where the two little squares look alike"""
    costs = np.full((top, H, W), np.inf)
    for d in range(1, top):
        costs[d, :, d:] = ndimage.uniform_filter(abs(left[:, d:] - right[:, :W - d]), window)
    return costs.argmin(0)

for window in (1, 7, 21):
    found = f * BASE / np.maximum(match(left, right, window), 1)
    print(f"window {window:>2}: pixels within 5 cm {(abs(found - z)[:, 30:] < 0.05).mean():.0%}")

def cloud(z):
    """Each pixel with its depth becomes a point: metres right, down and forward"""
    return np.stack([(u - cx) * z / f, (v - cy) * z / f, z], -1).reshape(-1, 3)

points = cloud(z)
print(points.shape, "| first point:", points[0].round(2))
box = points[(points[:, 2] < 1.3)]
print("first box, metres wide and tall:", np.ptp(box, axis=0)[:2].round(2))

def warehouse(n=6000):
    """A floor seen by a tilted scanner, with three boxes on it: position and three sizes"""
    floor = np.c_[rng.uniform(-2, 2, n), rng.uniform(1, 5, n), np.zeros(n)]
    out = [floor]
    for x, y, w, d, h in BOXES:
        top = np.c_[rng.uniform(x, x + w, 500), rng.uniform(y, y + d, 500), np.full(500, h)]
        side = np.c_[rng.uniform(x, x + w, 400), np.full(400, y), rng.uniform(0, h, 400)]
        out += [top, side]
    p = np.concatenate(out) + rng.normal(0, 0.008, (n + 900 * len(BOXES), 3))
    a = np.radians(25)                                           # the scanner looks down
    turn = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
    return p @ turn.T

BOXES = [(-1.5, 2, 0.6, 0.4, 0.5), (0, 2.5, 0.8, 0.6, 0.3), (1, 3.5, 0.4, 0.4, 0.9)]

def plane(points, tolerance=0.02, tries=200):
    """RANSAC: the plane that touches the most points. Returns direction, distance, who is on it"""
    best = None
    for _ in range(tries):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        up = np.cross(b - a, c - a); up /= np.linalg.norm(up)
        on = abs((points - a) @ up) < tolerance
        if best is None or on.sum() > best[2].sum(): best = up * np.sign(up[2]), a, on
    return best

P = warehouse()
up, a, floor = plane(P)
print(f"{len(P)} points, {floor.sum()} on the floor")
print(f"the scanner is tilted by {np.degrees(np.arccos(up[2])):.1f} degrees")

def groups(p, near=0.15):
    """Points closer than `near` belong to the same object"""
    label, tree, n = np.full(len(p), -1), cKDTree(p), 0
    for i in range(len(p)):
        if label[i] >= 0: continue
        todo, label[i] = [i], n
        while todo:
            new = [j for j in tree.query_ball_point(p[todo.pop()], near) if label[j] < 0]
            label[new] = n; todo += new
        n += 1
    return label

height = (P - a) @ up
above = height > 0.04
flat = P - np.outer(height, up)                                  # each point, moved to the floor
right_ = np.cross([0, 1, 0], up); right_ /= np.linalg.norm(right_)
ahead = np.cross(up, right_)
label = groups(P[above])
for k in range(label.max() + 1):
    mine = np.flatnonzero(above)[label == k]
    if len(mine) < 50: continue                                  # a few stray points
    size = lambda t: np.subtract(*np.percentile(t, [99, 1]))     # ignore the last few points
    w, d = size(flat[mine] @ right_), size(flat[mine] @ ahead)
    h = np.percentile(height[mine], 95)
    print(f"box {k}: {w:.2f} x {d:.2f} x {h:.2f} m = {1000 * w * d * h:.0f} litres")
print("true volumes:", [round(1000 * w * d * h) for _, _, w, d, h in BOXES])

def align(a, b):
    """The rotation and the shift that bring a onto b, when we know who corresponds to whom"""
    A, B = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - A).T @ (b - B))
    flip = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])   # a rotation, not a mirror
    R = Vt.T @ flip @ U.T
    return R, B - R @ A

def icp(a, b, rounds=30):
    """Nobody tells us who corresponds to whom: take the nearest, align, repeat"""
    tree, moved, story = cKDTree(b), a.copy(), []
    for _ in range(rounds):
        d, near = tree.query(moved)
        story.append(d.mean())
        R, t = align(moved, b[near])
        moved = moved @ R.T + t
    return moved, story

def turned(p, degrees, shift):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return p @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + shift

first, second = P[above][::2], P[above][1::2]                    # two scans, different points
for degrees in (10, 120):
    start = turned(first, degrees, [0.1, 0.05, 0])
    moved, story = icp(start, second)
    off = lambda p: 100 * np.linalg.norm(p - first, axis=1).mean()
    print(f"turned by {degrees:>3} degrees: from {off(start):.0f} cm to {off(moved):.1f} cm off")

true = z.ravel()
guess = 1 / (0.35 / true + 0.1) + rng.normal(0, 0.01, true.size) # right order, wrong metres
known = rng.choice(true.size, 20, replace=False)                 # 20 points measured with a laser
A = np.c_[1 / guess[known], np.ones(20)]
k, b = np.linalg.lstsq(A, 1 / true[known], rcond=None)[0]
fixed = 1 / (k / guess + b)
i, j = rng.integers(0, true.size, (2, 5000)); different = true[i] != true[j]
same = ((guess[i] < guess[j]) == (true[i] < true[j]))[different]
print(f"which one is nearer? right {same.mean():.0%} of the times")
print(f"error as it is {abs(guess - true).mean():.2f} m,",
      f"after 20 measurements {100 * abs(fixed - true).mean():.1f} cm")
