"""Pose estimation: from joints to angles

A box says where a person is, not what they are doing. You build a network that finds seven joints, measure the knee angle, count squats and work out how a box is turned.
https://futureintelligence.space/academy/paths/computer-vision-engineer/pose-estimation
"""
import numpy as np
import torch
from scipy.optimize import least_squares
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

def angle(a, b, c):
    """The angle in b, in degrees, between the segments b-a and b-c"""
    u, v = np.subtract(a, b), np.subtract(c, b)
    cos = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

hip, knee, ankle = (100, 100), (104, 160), (100, 220)            # x, y in pixels
print(f"standing:  {angle(hip, knee, ankle):.0f} degrees")
print(f"squatting: {angle((60, 150), knee, ankle):.0f} degrees")

JOINTS = ["head", "neck", "hip", "elbow", "hand", "knee", "foot"]
BONES = [(0, 1), (1, 2), (1, 3), (3, 4), (2, 5), (5, 6)]
SIZE = 64

def people(n):
    """n side views of a person, drawn with sticks: noisy photos and the true joints"""
    tilt = lambda low, high: torch.deg2rad(torch.empty(n).uniform_(low, high))
    def step(start, a, length):
        return start + length * scale * torch.stack([a.sin(), a.cos()], 1)
    scale = torch.empty(n, 1).uniform_(0.8, 1.1)
    neck = torch.stack([torch.empty(n).uniform_(24, 40), torch.empty(n).uniform_(14, 20)], 1)
    head, hip = step(neck, tilt(150, 210), 7), step(neck, tilt(-25, 25), 17)
    elbow = step(neck, tilt(-80, 80), 10); hand = step(elbow, tilt(-110, 110), 9)
    knee = step(hip, tilt(-10, 80), 12); foot = step(knee, tilt(-60, 10), 12)
    joints = torch.stack([head, neck, hip, elbow, hand, knee, foot], 1)
    grid = torch.stack(torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="xy"), -1)
    photo = torch.zeros(n, SIZE, SIZE)
    for a, b in BONES:                                           # how far each pixel is from it
        A, along = joints[:, a, None, None], (joints[:, b] - joints[:, a])[:, None, None]
        t = (((grid - A) * along).sum(-1) / (along ** 2).sum(-1)).clamp(0, 1)[..., None]
        photo = torch.maximum(photo, ((grid - A - t * along).norm(dim=-1) < 1.6).float())
    photo = torch.maximum(photo, ((grid - head[:, None, None]).norm(dim=-1) < 3.5).float())
    return photo[:, None] + 0.35 * torch.randn(n, 1, SIZE, SIZE), joints

X, J = people(1000)
Xt, Jt = people(300)
print("photos:", tuple(X.shape), "| joints:", tuple(J.shape))

def heatmaps(joints, spread=1.5):
    """One 32 x 32 map per joint: 1 on the joint, falling to 0 around it"""
    r = torch.arange(SIZE // 2)
    x, y = joints[..., 0, None, None] / 2, joints[..., 1, None, None] / 2
    return torch.exp(-((r[None, :] - x) ** 2 + (r[:, None] - y) ** 2) / (2 * spread ** 2))

one = heatmaps(torch.tensor([[[20.0, 12.0]]]))[0, 0]             # a joint in (20, 12)
print((one[4:9, 7:14] * 100).round().int())

def layer(i, o, step=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, step, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())

class Maps(nn.Module):
    """A small U: it ends with one map per joint"""
    def __init__(self, c=16):
        super().__init__()
        self.a, self.b = layer(1, c, 2), nn.Sequential(layer(c, 2 * c, 2), layer(2 * c, 2 * c))
        self.c = nn.Sequential(layer(2 * c, 3 * c, 2), layer(3 * c, 2 * c))
        self.last = nn.Sequential(layer(5 * c, 2 * c), nn.Conv2d(2 * c, len(JOINTS), 1))
    def forward(self, x):
        a = self.a(x); b = self.b(a); c = self.c(b)
        up = lambda t: F.interpolate(t, size=32, mode="bilinear")
        return self.last(torch.cat([a, up(b), up(c)], 1))

class Numbers(nn.Module):
    """The direct road: photo in, 14 numbers out"""
    def __init__(self, c=16):
        super().__init__()
        self.net = nn.Sequential(layer(1, c, 2), layer(c, 2 * c, 2), layer(2 * c, 3 * c, 2),
                                 nn.Flatten(), nn.Linear(3 * c * 64, 128), nn.ReLU(),
                                 nn.Linear(128, 2 * len(JOINTS)))
    def forward(self, x): return self.net(x).view(-1, len(JOINTS), 2)

def train(net, target, epochs=10):
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(32):
            loss = F.mse_loss(net(X[i]), target[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

def peak(maps):
    """The brightest cell of each map, back in pixels of the photo"""
    best = maps.flatten(2).argmax(-1)
    return torch.stack([best % 32, best // 32], -1).float() * 2

direct, maps = train(Numbers(), J / SIZE), train(Maps(), heatmaps(J) * 10)
with torch.no_grad():
    by_numbers, seen = direct(Xt) * SIZE, maps(Xt)
error = lambda guess: (guess - Jt).norm(dim=-1)                  # distance from the true joint
for name, guess in (("14 numbers", by_numbers), ("heatmaps", peak(seen))):
    e = error(guess)
    print(f"{name:<11} average error {e.mean():.2f} pixels |",
          f"within 3 pixels {(e < 3).float().mean():.0%}")

def refine(maps):
    """Average of the cells around the peak, weighted by brightness: finer than a single cell"""
    cell = (peak(maps) / 2).long(); out = torch.zeros(*cell.shape)
    for i, j in np.ndindex(*cell.shape[:2]):
        cx, cy = cell[i, j].tolist()
        x0, x1, y0, y1 = max(cx - 2, 0), min(cx + 3, 32), max(cy - 2, 0), min(cy + 3, 32)
        w = maps[i, j, y0:y1, x0:x1].clamp(min=0)
        out[i, j, 0] = (w.sum(0) * torch.arange(x0, x1)).sum() / w.sum()
        out[i, j, 1] = (w.sum(1) * torch.arange(y0, y1)).sum() / w.sum()
    return out * 2

fine = refine(seen)
print(f"brightest cell {error(peak(seen)).mean():.2f} pixels,",
      f"with the average {error(fine).mean():.2f}")
for name, e in zip(JOINTS, error(fine).mean(0)): print(f"  {name:<6}{e:.2f}")

def oks(guess, real, area, tolerance):
    """Object Keypoint Similarity: 1 = perfect. Each joint has its own tolerance"""
    d2 = ((np.asarray(guess, float) - real) ** 2).sum(-1)
    return np.exp(-d2 / (2 * area * (2 * np.asarray(tolerance)) ** 2)).mean()

eye, hip_ = 0.025, 0.107                                         # values used by COCO
for name, size in (("close person", 300), ("far person", 60)):
    print(name, "| 8 pixels off:",
          f"eye {oks([[8, 0]], [[0, 0]], size ** 2 / 2, [eye]):.2f},",
          f"hip {oks([[8, 0]], [[0, 0]], size ** 2 / 2, [hip_]):.2f}")

rng = np.random.default_rng(3)
t = np.arange(0, 20, 1 / 15)                                     # 20 seconds, 15 frames a second
true = 130 + 45 * np.cos(2 * np.pi * t / 4)                      # five squats
knee_angle = true + rng.normal(0, 9, len(t))
knee_angle[rng.choice(len(t), 6, replace=False)] = 60            # six frames badly wrong

def count(angles, down, up):
    """A squat is: go below `down`, then back above `up`"""
    done, low = 0, False
    for a in angles:
        if a < down: low = True
        elif a > up and low: done, low = done + 1, False
    return done

def median(a, k=7):
    """Each value becomes the middle one among itself and its neighbours"""
    return np.array([np.median(a[max(0, i - k // 2):i + k // 2 + 1]) for i in range(len(a))])

print("true squats: 5")
print("one threshold, raw angles:    ", count(knee_angle, 110, 110))
print("two thresholds, raw angles:   ", count(knee_angle, 100, 150))
print("two thresholds, median of 7:  ", count(median(knee_angle), 100, 150))

f, center = 800, np.array([320, 240])
box = np.array([[x, y, z] for x in (0, .3) for y in (0, .2) for z in (0, .15)])     # metres

def turn(r):
    """Rotation by |r| radians around the direction of r"""
    a = np.linalg.norm(r) + 1e-12; x, y, z = r / a
    C = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * C + (1 - np.cos(a)) * C @ C

def project(pose):
    p = box @ turn(pose[:3]).T + pose[3:]
    return f * p[:, :2] / p[:, 2:] + center

real = np.array([0.4, -0.6, 0.2, 0.1, -0.05, 1.5])               # 3 for turning, 3 for position
corners = project(real) + rng.normal(0, 1, (8, 2))               # a network, 1 pixel off
found = least_squares(lambda p: (project(p) - corners).ravel(), [0, 0, 0, 0, 0, 1.0]).x
twist = np.degrees(np.linalg.norm(found[:3] - real[:3]))
off = 1000 * np.linalg.norm(found[3:] - real[3:])
print(f"position: {found[3:].round(3)} metres, {off:.0f} mm off")
print(f"rotation: about {twist:.1f} degrees off")
