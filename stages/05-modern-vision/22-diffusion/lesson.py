"""Diffusion: generating by removing noise

A complete generative model in two dimensions, then the leap to images.
https://futureintelligence.space/academy/paths/computer-vision-engineer/diffusion
"""
import math, torch
from torch import nn
from sklearn.datasets import make_moons
torch.manual_seed(0)

X, y = make_moons(4000, noise=0.05, random_state=0)
X = torch.tensor(X, dtype=torch.float32); X = (X - X.mean(0)) / X.std(0); y = torch.tensor(y)

T = 200
beta = torch.linspace(1e-4, 0.05, T); abar = (1 - beta).cumprod(0)       # how much signal survives at step t
print(f"signal left at the last step: {abar[-1].sqrt():.3f}")

class Denoiser(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.cls = nn.Embedding(3, 32)                                   # class 2 means "no condition"
        self.net = nn.Sequential(nn.Linear(2 + 32 + 32, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
    def forward(self, x, t, c):
        f = torch.exp(torch.linspace(0, math.log(1000), 16)) * (t[:, None] / T)
        return self.net(torch.cat([x, f.sin(), f.cos(), self.cls(c)], 1))

model = Denoiser(); opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
for step in range(4000):
    i = torch.randint(0, len(X), (256,)); t = torch.randint(0, T, (256,)); eps = torch.randn(256, 2)
    a = abar[t][:, None]
    xt = a.sqrt() * X[i] + (1 - a).sqrt() * eps                          # jump to step t in one go
    c = torch.where(torch.rand(256) < 0.15, 2, y[i])                     # sometimes hide the class
    loss = ((model(xt, t, c) - eps) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()

@torch.inference_mode()
def generate(n, cls, steps=40, guidance=1.0):                            # DDIM sampling
    x = torch.randn(n, 2); ts = torch.linspace(T - 1, 0, steps).long()
    for k, t in enumerate(ts):
        tt = t.repeat(n); cond = model(x, tt, torch.full((n,), cls)); free = model(x, tt, torch.full((n,), 2))
        eps = free + guidance * (cond - free)
        x0 = (x - (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()           # current guess of the clean point
        a = abar[ts[k + 1]] if k + 1 < steps else torch.tensor(1.0)
        x = a.sqrt() * x0 + (1 - a).sqrt() * eps
    return x

noise = torch.cdist(torch.randn(500, 2), X).min(1).values.mean()
print(f"distance from the data: pure noise {noise:.3f}, real points {torch.cdist(X[:500], X[500:]).min(1).values.mean():.3f}")
for g in (1.0, 4.0):
    s = torch.cat([generate(500, 0, guidance=g), generate(500, 1, guidance=g)]); want = torch.arange(1000) // 500
    dist, near = torch.cdist(s, X).min(1)
    print(f"guidance {g}: distance {dist.mean():.3f}, right class {(y[near] == want).float().mean():.1%}, spread {s[:500].std(0).mean():.2f}")
