"""Diffusion models: creating images from noise

Image generators start from pure noise and clean it one step at a time. You build the complete mechanism on small data, guidance included, and see when synthetic data really helps.
https://futureintelligence.space/academy/paths/computer-vision-engineer/diffusion
"""
import math
import torch
from sklearn.datasets import load_sample_image, make_moons
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

T = 200
noise_added = torch.linspace(1e-4, 0.05, T)                      # a little at each step, then more
kept = (1 - noise_added).cumprod(0)                              # how much of the photo survives

def dirty(x, t, noise):
    """Jump straight to step t, without going through the ones before"""
    a = kept[t].view(-1, *[1] * (x.dim() - 1))
    return a.sqrt() * x + (1 - a).sqrt() * noise

flower = torch.tensor(load_sample_image("flower.jpg")[20:400, 130:510] / 127.5 - 1).float()
photo = F.interpolate(flower.permute(2, 0, 1)[None], size=(96, 96), mode="area")
print(" step   photo   noise")
for t in (0, 25, 50, 100, 199):
    print(f"{t:>5}{kept[t].sqrt():>8.0%}{(1 - kept[t]).sqrt():>8.0%}")

points, which = make_moons(4000, noise=0.05, random_state=0)
X = torch.tensor(points).float()
X = (X - X.mean(0)) / X.std(0)                                   # centred, with spread 1
which = torch.tensor(which)                                      # 0 = upper moon, 1 = lower moon
gap = lambda s: torch.cdist(s, X).amin(1).mean().item()        # distance from the nearest real one
print(f"distance from the data: random points {gap(torch.randn(500, 2)):.3f},",
      f"real points {torch.cdist(X[:500], X[500:]).amin(1).mean():.3f}")

ANY = 2                                                         # "I am not telling you which moon"

class Denoiser(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.kind = nn.Embedding(3, 32)
        self.net = nn.Sequential(nn.Linear(2 + 32 + 32, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))

    def forward(self, x, when, kind):                            # when: from 0 to 1
        f = torch.exp(torch.linspace(0, math.log(1000), 16)) * when[:, None]
        return self.net(torch.cat([x, f.sin(), f.cos(), self.kind(kind)], 1))

def train(example, steps=4000):
    """example(x, noise) gives: the dirty point, the moment and the right answer"""
    torch.manual_seed(0)
    net = Denoiser()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(X), (256,))
        x, when, answer = example(X[i], torch.randn(256, 2))
        kind = torch.where(torch.rand(256) < 0.15, ANY, which[i])        # sometimes hide the moon
        loss = ((net(x, when, kind) - answer) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); plan.step()
    return net.eval()

def guess_the_noise(x, noise):
    t = torch.randint(0, T, (len(x),))
    return dirty(x, t, noise), t / T, noise

net = train(guess_the_noise)
t = torch.full((500,), 60)
noise = torch.randn(500, 2)
with torch.no_grad(): found = net(dirty(X[:500], t, noise), t / T, which[:500])
print(f"error on the noise: {((found - noise) ** 2).mean():.2f} (always answering zero: 1.00)")

@torch.no_grad()
def generate(n, kind, steps=40, guidance=1.0):
    """From pure noise to data. Returns all the stages: the last one is the result"""
    x, path = torch.randn(n, 2), []
    moments = torch.linspace(T - 1, 0, steps).long()
    for k, t in enumerate(moments):
        when = (t / T).repeat(n)
        aimed = net(x, when, torch.full((n,), kind))
        free = net(x, when, torch.full((n,), ANY))
        noise = free + guidance * (aimed - free)
        clean = (x - (1 - kept[t]).sqrt() * noise) / kept[t].sqrt()     # my guess of the end point
        a = kept[moments[k + 1]] if k + 1 < steps else torch.tensor(1.0)
        x = a.sqrt() * clean + (1 - a).sqrt() * noise                    # go back a little
        path.append(x)
    return path

torch.manual_seed(1)
path = generate(1000, 0)
for k in (0, 19, 29, 39):
    print(f"after {k + 1:>2} steps: distance from the data {gap(path[k]):.3f}")

def report(points, kind):
    right = (which[torch.cdist(points, X).argmin(1)] == kind).float().mean()
    spread = points.std(0).mean()
    return f"distance {gap(points):.3f} | right moon {right:.0%} | spread {spread:.2f}"

torch.manual_seed(1)
for guidance in (0.0, 1.0, 4.0):
    print(f"guidance {guidance}: {report(generate(1000, 0, guidance=guidance)[-1], 0)}")
print(f"real points:  {report(X[which == 0], 0)}")

def guess_the_way(x, noise):
    """Flow matching: walk straight from noise to data, and learn the direction"""
    when = torch.rand(len(x))
    w = when[:, None]
    return (1 - w) * noise + w * x, when, x - noise

flow = train(guess_the_way)

@torch.no_grad()
def walk(n, kind, steps):
    x = torch.randn(n, 2)
    for k in range(steps):
        x = x + flow(x, torch.full((n,), k / steps), torch.full((n,), kind)) / steps
    return x

torch.manual_seed(1)
print("steps   diffusion   flow matching")
for steps in (3, 6, 12, 40):
    a, b = gap(generate(1000, 0, steps)[-1]), gap(walk(1000, 0, steps))
    print(f"{steps:>5}{a:>12.3f}{b:>16.3f}")
