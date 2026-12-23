"""Transfer learning with little data

Reusing learnt features: freezing, unfreezing, choosing learning rates.
https://futureintelligence.space/academy/paths/computer-vision-engineer/transfer-learning
"""
import copy, numpy as np, torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0)

S = 24; yy, xx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")
def draw(kind):
    r = torch.randint(5, 8, ()).item(); cy, cx = torch.randint(r, S - r, (2,)).tolist()
    dy, dx = yy - cy, xx - cx; box = (dy.abs() < r) & (dx.abs() < r); disc = dy ** 2 + dx ** 2 < r * r
    m = [box, disc, box & (dy.abs() < 2), box & (dx.abs() < 2), box & ((dy - dx).abs() < 2),      # square, disc, bars, diagonal
         disc & (dy ** 2 + dx ** 2 > (r - 2) ** 2),                                              # ring
         box & (dy > 0), box & ((dy.abs() < 2) | (dx.abs() < 2)),                                 # half, plus
         box & (((dy - dx).abs() < 2) | ((dy + dx).abs() < 2)), box & (dy > dx)][kind]            # X, triangle
    return torch.randn(1, S, S) * 0.5 + m * (0.8 + 0.4 * torch.rand(()))
def dataset(kinds, n): return torch.stack([draw(k) for k in kinds for _ in range(n)]), torch.arange(len(kinds)).repeat_interleave(n)

conv = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())
def backbone(): return nn.Sequential(conv(1, 32), nn.MaxPool2d(2), conv(32, 64), nn.MaxPool2d(2), conv(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())

def train(model, X, y, groups, steps, freeze=None):
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    for _ in range(steps):
        model.train()
        if freeze is not None: freeze.eval()                # frozen also means frozen batch-norm statistics
        i = torch.randint(0, len(X), (min(64, len(X)),))
        loss = F.cross_entropy(model(X[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()

source = nn.Sequential(backbone(), nn.Linear(128, 7))
train(source, *dataset(range(7), 400), [{"params": source.parameters(), "lr": 3e-3}], 600)

NEW = (7, 8, 9)                                              # plus, X and triangle: never seen by the backbone
Xte, yte = dataset(NEW, 200)
def experiment(mode, seed, per_class=10):
    torch.manual_seed(seed); Xtr, ytr = dataset(NEW, per_class)
    b = backbone() if mode == "from scratch" else copy.deepcopy(source[0])
    m = nn.Sequential(b, nn.Linear(128, 3)); head = {"params": m[1].parameters(), "lr": 3e-3}
    if mode == "frozen features":
        for p in b.parameters(): p.requires_grad = False
        train(m, Xtr, ytr, [head], 200, freeze=b)
    else:
        lr_b = 3e-3 if mode == "from scratch" else 3e-4      # fine-tuning: gentle on the backbone
        train(m, Xtr, ytr, [{"params": b.parameters(), "lr": lr_b}, head], 200)
    m.eval()
    with torch.inference_mode(): return (m(Xte).argmax(1) == yte).float().mean().item()

for mode in ("from scratch", "frozen features", "fine-tuned"):
    acc = [experiment(mode, s) for s in range(5)]
    print(f"{mode:16s} {np.mean(acc):.1%} (worst of 5 runs {min(acc):.1%})")
