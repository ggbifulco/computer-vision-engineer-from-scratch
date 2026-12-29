"""Learning from photos without labels

Photos are plentiful, labels are not. You train a network without ever telling it what it is looking at, and with 5 labels per class you reach 94%. Then you see the ideas behind DINO and MAE.
https://futureintelligence.space/academy/paths/computer-vision-engineer/self-supervised-vision
"""
import copy
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)
rng = np.random.default_rng(0)

digits = load_digits()
X = torch.tensor(digits.images / 16).float()[:, None]
y = digits.target                                                # only for the final exam

def view(x):
    """The same photos, turned, resized, moved and dirtied a little: the digit is still that one"""
    n = len(x)
    angle, scale = (torch.rand(n) - 0.5) * 0.7, 1 + (torch.rand(n) - 0.5) * 0.4
    dx, dy = ((torch.rand(2, n) - 0.5) * 0.5)
    rows = [torch.stack([scale * angle.cos(), -scale * angle.sin(), dx], 1),
            torch.stack([scale * angle.sin(), scale * angle.cos(), dy], 1)]
    grid = F.affine_grid(torch.stack(rows, 1), x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False) + 0.1 * torch.randn_like(x)

two = view(X[:1]), view(X[:1])
print("two views of the same photo:", tuple(two[0].shape),
      f"| average difference {(two[0] - two[1]).abs().mean():.2f}")

def contrast(a, b, heat=5.0):
    """Each view must recognise its twin among all the others"""
    z = F.normalize(torch.cat([a, b]), dim=1)                    # 2n vectors of length 1
    table = z @ z.T * heat
    table.fill_diagonal_(-1e9)                                # comparing with yourself is cheating
    n = len(a)
    twin = torch.cat([torch.arange(n) + n, torch.arange(n)])     # where my other view is
    return F.cross_entropy(table, twin)

v = torch.eye(4)                                                 # 4 photos, 4 different vectors
print(f"twins equal, others different: loss {contrast(v, v):.2f}")
print(f"everything equal:              loss {contrast(v * 0 + 1, v * 0 + 1):.2f}")
print(f"twins mixed up:                loss {contrast(v, v.roll(1, 0)):.2f}")

def layer(a, b): return [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU()]

encoder = nn.Sequential(*layer(1, 32), *layer(32, 64), nn.MaxPool2d(2), *layer(64, 64),
                        nn.AdaptiveAvgPool2d(2), nn.Flatten())   # 256 numbers per photo
untrained = copy.deepcopy(encoder)
head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 32))

opt = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=2e-3)
for epoch in range(31):
    total = 0
    for i in torch.randperm(1792).split(256):
        loss = contrast(head(encoder(view(X[i]))), head(encoder(view(X[i]))))
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item() / 7
    if epoch % 10 == 0: print(f"epoch {epoch:>2}: loss {total:.2f}")

@torch.no_grad()
def describe(net):
    f = net.eval()(X).numpy()
    return (f - f.mean(0)) / (f.std(0) + 1e-6)

def exam(f, labels, tries=20):
    """A linear classifier that sees only a few labels per digit"""
    got = []
    for _ in range(tries):
        a = [rng.choice(np.where(y == d)[0], labels, replace=False) for d in range(10)]
        a = np.concatenate(a)
        b = np.setdiff1d(np.arange(len(y)), a)
        model = LogisticRegression(max_iter=2000, C=0.1).fit(f[a], y[a])
        got.append(model.score(f[b], y[b]))
    return np.mean(got)

ways = {"pixels as they are": X.flatten(1).numpy(), "untrained network": describe(untrained),
        "self-supervised": describe(encoder)}
result = {name: [exam(f, n) for n in (1, 5, 20)] for name, f in ways.items()}
print(f"{'labels per digit':<20}{1:>7}{5:>7}{20:>7}")
for name, row in result.items(): print(f"{name:<20}" + "".join(f"{v:>7.1%}" for v in row))

torch.manual_seed(5)
turned = view(X)                                              # the same digits, photographed badly

@torch.no_grad()
def nearest(net):
    """For each badly taken photo, the most similar among the original ones (not itself)"""
    a = F.normalize(net(turned).flatten(1), dim=1)
    b = F.normalize(net(X).flatten(1), dim=1)
    return (a @ b.T).fill_diagonal_(-1).argmax(1).numpy()

for name, net in (("pixels as they are", nn.Identity()), ("untrained network", untrained),
                  ("self-supervised", encoder)):
    print(f"{name:<20} the most similar is the same digit: {(y[nearest(net)] == y).mean():.1%}")

def hide(x, share=0.75, p=2):
    """Cover a share of the 2 x 2 patches with zeros, as MAE does"""
    b, _, h, w = x.shape
    n = (h // p) * (w // p)
    order = torch.rand(b, n).argsort(1)
    seen = (order < round(n * (1 - share))).float().view(b, 1, h // p, w // p)
    seen = F.interpolate(seen, scale_factor=p)                   # from patches to pixels
    return x * seen, seen

torch.manual_seed(0)
painter = nn.Sequential(*layer(2, 64), *layer(64, 64), *layer(64, 64), *layer(64, 64),
                        nn.Conv2d(64, 1, 1))
opt = torch.optim.AdamW(painter.parameters(), lr=3e-3)
for epoch in range(30):
    for i in torch.randperm(1500).split(128):
        part, seen = hide(X[i])
        miss = (painter(torch.cat([part, seen], 1)) - X[i]) ** 2 * (1 - seen)
        opt.zero_grad(); (miss.sum() / (1 - seen).sum()).backward(); opt.step()

part, seen = hide(X[1500:])
with torch.no_grad(): full = painter.eval()(torch.cat([part, seen], 1))
error = lambda guess: (((guess - X[1500:]) ** 2 * (1 - seen)).sum() / (1 - seen).sum()).item()
print(f"error on the hidden pixels: always grey {error(X[:1500].mean()):.3f},",
      f"average digit {error(X[:1500].mean(0)):.3f}, network {error(full):.3f}")
