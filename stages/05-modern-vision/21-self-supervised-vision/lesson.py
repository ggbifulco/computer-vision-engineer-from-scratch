"""Learning from images without labels

Contrast, distillation and reconstruction: SimCLR, DINO, MAE.
https://futureintelligence.space/academy/paths/computer-vision-engineer/self-supervised-vision
"""
import copy, numpy as np, torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
torch.manual_seed(0); rng = np.random.default_rng(0)

d = load_digits(); X = torch.tensor(d.images / 16, dtype=torch.float32)[:, None]; y = d.target

def view(x):
    """A random small rotation, scale and shift, plus noise: things that do not change the digit."""
    n = len(x); a = (torch.rand(n) - .5) * 0.7; s = 1 + (torch.rand(n) - .5) * 0.4
    theta = torch.stack([torch.stack([s * a.cos(), -s * a.sin(), (torch.rand(n) - .5) * .5], 1),
                         torch.stack([s * a.sin(), s * a.cos(), (torch.rand(n) - .5) * .5], 1)], 1)
    return F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False) + 0.1 * torch.randn_like(x)

conv = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())
encoder = nn.Sequential(conv(1, 32), conv(32, 64), nn.MaxPool2d(2), conv(64, 64), nn.AdaptiveAvgPool2d(2), nn.Flatten())
random_net = copy.deepcopy(encoder)
head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 32))      # used in training, then thrown away

def nt_xent(a, b, t=0.2):
    z = F.normalize(torch.cat([a, b]), dim=1); sim = z @ z.T / t
    sim.fill_diagonal_(-1e9)                                                  # you are not your own neighbour
    n = len(a); target = torch.cat([torch.arange(n) + n, torch.arange(n)])    # my partner is the other view
    return F.cross_entropy(sim, target)

opt = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=2e-3)
for epoch in range(30):
    for i in torch.randperm(len(X)).split(256):
        loss = nt_xent(head(encoder(view(X[i]))), head(encoder(view(X[i]))))
        opt.zero_grad(); loss.backward(); opt.step()

@torch.inference_mode()
def feats(net): f = net.eval()(X).numpy(); return (f - f.mean(0)) / (f.std(0) + 1e-6)

def probe(f, per_class=5, runs=20):
    acc = []
    for _ in range(runs):
        tr = np.concatenate([rng.choice(np.where(y == c)[0], per_class, replace=False) for c in range(10)])
        te = np.setdiff1d(np.arange(len(y)), tr)
        acc.append(LogisticRegression(max_iter=2000, C=0.1).fit(f[tr], y[tr]).score(f[te], y[te]))
    return np.mean(acc)

for name, f in {"raw pixels": X.flatten(1).numpy(), "random network": feats(random_net), "self-supervised": feats(encoder)}.items():
    print(f"{name:16s} linear probe, 5 labels per class: {probe(f):.1%}")
f = feats(encoder); f = f / np.linalg.norm(f, axis=1, keepdims=True)
s = f @ f.T; np.fill_diagonal(s, -1); print(f"nearest neighbour has the same digit: {(y[s.argmax(1)] == y).mean():.1%}")
