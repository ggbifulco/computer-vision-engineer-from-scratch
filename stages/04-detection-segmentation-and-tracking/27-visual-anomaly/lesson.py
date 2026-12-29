"""Finding defects with few defective photos

In a factory you have thousands of good pieces and almost no defects to show the network. You build a quality check that learns only from the good pieces and points to where to look.
https://futureintelligence.space/academy/paths/computer-vision-engineer/visual-anomaly
"""
import numpy as np
import torch
from scipy import ndimage
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)
rng = np.random.default_rng(0)
S = 64
yy, xx = np.mgrid[:S, :S]

def biscuit(defect=None):
    """A round biscuit with 8 holes, never in the same place. Returns photo and defect mask"""
    cx, cy, turn = 32 + rng.normal(0, 1.5), 32 + rng.normal(0, 1.5), rng.uniform(0, 2 * np.pi)
    far = np.hypot(xx - cx, yy - cy)
    grain = ndimage.gaussian_filter(rng.normal(0, 1, (S, S)), 1.5)
    img = 0.15 + 0.55 * (far < 25) + 0.2 * grain
    mask = np.zeros((S, S), bool)
    around = turn + np.arange(8) * np.pi / 4
    holes = list(zip(cx + 14 * np.cos(around), cy + 14 * np.sin(around)))
    if defect == "missing hole": holes = holes[1:]
    for hx, hy in holes: img[np.hypot(xx - hx, yy - hy) < 2.2] = 0.3
    a = rng.uniform(0, 2 * np.pi); px, py = cx + 12 * np.cos(a), cy + 12 * np.sin(a)
    if defect == "crack":
        b = rng.uniform(0, np.pi)
        along = (xx - px) * np.cos(b) + (yy - py) * np.sin(b)
        across = (yy - py) * np.cos(b) - (xx - px) * np.sin(b)
        mask = (abs(across) < 0.8) & (abs(along) < 9)
        img[mask] = 0.35
    if defect == "burn":
        mask = np.hypot(xx - px, yy - py) < 5; img[mask] -= 0.2
    if defect == "bite":
        px, py = cx + 25 * np.cos(a), cy + 25 * np.sin(a)
        mask = (np.hypot(xx - px, yy - py) < 7) & (far < 25); img[mask] = 0.15
    return (img + rng.normal(0, 0.02, (S, S))).astype(np.float32), mask

DEFECTS = ["crack", "burn", "bite", "missing hole"]
good = np.stack([biscuit()[0] for _ in range(200)])
test = [(k, *biscuit(k)) for k in [None] * 100 + DEFECTS * 25]
kinds = np.array([k or "good" for k, _, _ in test]); photos = np.stack([p for _, p, _ in test])
print(f"{len(good)} good biscuits to learn from, {len(test)} to examine")

def report(name, score):
    parts = []
    for k in DEFECTS:
        use = (kinds == "good") | (kinds == k)
        parts.append(f"{k} {roc_auc_score(kinds[use] != 'good', score[use]):.2f}")
    print(f"{name:<18}", " | ".join(parts))

average = good.mean(0)
report("average biscuit", abs(photos - average).mean((1, 2)))
report("same, worst pixel", abs(photos - average).max((1, 2)))

class Eye(nn.Module):
    """A small network trained on another job: it will only lend us its features"""
    def __init__(self, classes=8, c=24):
        super().__init__()
        layer = lambda i, o, step: nn.Sequential(nn.Conv2d(i, o, 3, step, 1, bias=False),
                                                 nn.BatchNorm2d(o), nn.ReLU())
        self.a, self.b = nn.Sequential(layer(1, c, 1), layer(c, c, 2)), layer(c, 2 * c, 2)
        self.last = nn.Linear(2 * c, classes)
    def forward(self, x): return self.last(self.b(self.a(x)).mean((2, 3)))

def shapes(n):
    """Eight kinds of drawing that have nothing to do with biscuits"""
    kind, out = rng.integers(0, 8, n), []
    for k in kind:
        a, w, (px, py) = rng.uniform(0, np.pi), rng.uniform(5, 12), rng.uniform(20, 44, 2)
        along = xx * np.cos(a) + yy * np.sin(a)
        far = np.hypot(xx - px, yy - py)
        img = [np.sin(along * 6 / w) > 0, np.sin(along * 6 / w) > 0.9, far < w, abs(far - w) < 1.5,
               (abs(xx - px) < w) & (abs(yy - py) < w), along > along.mean(),
               (np.sin(xx * 6 / w) > 0.5) & (np.sin(yy * 6 / w) > 0.5),
               ndimage.gaussian_filter(rng.normal(0, 1, (S, S)), 2) > 0][k]
        img = 0.5 + rng.choice([-1, 1]) * rng.uniform(0.2, 0.5) * img
        out.append(img + rng.normal(0, 0.03, (S, S)))
    return torch.tensor(np.stack(out), dtype=torch.float32)[:, None], torch.tensor(kind)

eye, (Z, k) = Eye(), shapes(1600)
opt = torch.optim.AdamW(eye.parameters(), lr=3e-3)
for _ in range(8):
    for i in torch.randperm(len(Z)).split(32):
        loss = F.cross_entropy(eye(Z[i]), k[i]); opt.zero_grad(); loss.backward(); opt.step()
eye.eval()
Zt, kt = shapes(300)
own = (eye(Zt).argmax(1) == kt).float().mean()
print(f"on its own job the network is right {own:.0%} of the times")

@torch.no_grad()
def patches(photos):
    """Each photo becomes 32 x 32 descriptions: fine details plus what is around them"""
    x = torch.tensor(photos)[:, None]
    a = eye.a(x); b = eye.b(a)
    h = torch.cat([a, F.interpolate(b, size=32, mode="bilinear")], 1)
    return F.avg_pool2d(h, 3, 1, 1).permute(0, 2, 3, 1)          # n, 32, 32, 72 numbers

memory = patches(good).reshape(-1, 72)
print("descriptions of good biscuits:", tuple(memory.shape))

def distances(photos, memory):
    """For each patch, how far the most similar good patch is"""
    h = patches(photos)
    d = [torch.cdist(q.reshape(-1, 72), memory).min(1).values for q in h]
    return torch.stack(d).reshape(-1, 32, 32).numpy()

some = memory[torch.randperm(len(memory))[:4000]]                # 2%: comparing with all is slow
heat = distances(photos, some)
report("nearest good patch", heat.max((1, 2)))

def coreset(memory, n):
    """Choose n descriptions that cover all the others: each time take the farthest one"""
    chosen = [0]; d = torch.cdist(memory, memory[:1])[:, 0]
    for _ in range(n - 1):
        chosen.append(d.argmax().item())
        d = torch.minimum(d, torch.cdist(memory, memory[chosen[-1:]])[:, 0])
    return memory[chosen]

pool = memory[torch.randperm(len(memory))[:40000]]
seen = kinds != "missing hole"                                   # the defects a patch can show
for n in (100, 1000):
    for name, m in (("at random", pool[:n]), ("well spread", coreset(pool, n))):
        s = distances(photos[seen], m).max((1, 2))
        print(f"{n:>4} descriptions {name:<11} AUROC {roc_auc_score(kinds[seen] != 'good', s):.2f}")
best = m
heat = distances(photos, best)
report("well spread, 1000", heat.max((1, 2)))

spare = np.stack([biscuit()[0] for _ in range(300)])             # good ones never seen before
normal = distances(spare, best).max((1, 2))
score = heat.max((1, 2))
for wanted in (0.05, 0.01):
    limit = np.quantile(normal, 1 - wanted)
    false = (score[kinds == "good"] > limit).mean()
    print(f"false alarms wanted {wanted:.0%}, obtained {false:.0%} |",
          ", ".join(f"{k} {(score[kinds == k] > limit).mean():.0%}" for k in DEFECTS))

def holes(photo):
    """The rule for what the patches do not see: count the dark spots inside the biscuit"""
    whole = ndimage.binary_fill_holes(ndimage.gaussian_filter(photo, 1) > 0.45)
    inside = ndimage.binary_erosion(whole, iterations=3)
    spots, _ = ndimage.label((ndimage.gaussian_filter(photo, 0.7) < 0.5) & inside)
    return int((np.bincount(spots.ravel())[1:] >= 6).sum())

n = np.array([holes(p) for p in photos])
for k in ("good", "missing hole"):
    counted = [int((n[kinds == k] == q).sum()) for q in (6, 7, 8)]
    print(f"{k:<13} photos with 6, 7, 8 holes:", counted)
limit = np.quantile(normal, 0.99)
stop = (score > limit) | (n != 8)
print("stopped:", ", ".join(f"{k} {stop[kinds == k].mean():.0%}" for k in ["good"] + DEFECTS))

def stopped(bad_rate, found, false_alarms, pieces=10000):
    bad = pieces * bad_rate
    real, wrong = bad * found, (pieces - bad) * false_alarms
    return real, wrong, real / (real + wrong)

for false in (0.05, 0.01, 0.001):
    real, wrong, share = stopped(0.002, 0.95, false)
    print(f"false alarms {false:.1%}: stopped {real + wrong:.0f} of 10,000,",
          f"really defective {share:.0%}")
