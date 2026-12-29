"""Reading a paper and redoing its experiment

Every week a method comes out that beats all the others. You learn to understand in five minutes whether you need it, to redo its experiment with ten seeds, to take it apart piece by piece and to find out how much is left in a fair comparison.
https://futureintelligence.space/academy/paths/computer-vision-engineer/reading-papers
"""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32); y = torch.tensor(y)
order = torch.tensor(np.random.default_rng(0).permutation(len(X)))
tr, va, te = order[:500], order[500:1000], order[1000:]          # few examples: easy to overfit

def mix(x, t, a, rng):
    """Equation 1 of the paper: a random blend of two examples and of their two answers"""
    lam = rng.beta(a, a); other = torch.tensor(rng.permutation(len(x)))
    return lam * x + (1 - lam) * x[other], lam * t + (1 - lam) * t[other]

rng = np.random.default_rng(1); some = tr[3:7]; t = F.one_hot(y[some], 10).float()
mx, mt = mix(X[some], t, 1.0, rng)
print("answers before:", y[some].tolist())
for row in mt: print("blended:", {k: round(v, 2) for k, v in enumerate(row.tolist()) if v > 0})

def train(blend=None, seed=0, noise=0.0, epochs=60, lr=3e-3, width=256, split=te):
    """One run. `blend` receives a batch and gives back another one. Returns the accuracy"""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    t = y[tr].clone(); bad = torch.tensor(rng.random(len(tr)) < noise)
    t[bad] = torch.tensor(rng.integers(0, 10, int(bad.sum())))   # some labels become random
    T = F.one_hot(t, 10).float()
    net = nn.Sequential(nn.Linear(64, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                        nn.Linear(width, 10))
    opt = torch.optim.Adam(net.parameters(), lr)
    for _ in range(epochs):
        for i in torch.tensor(rng.permutation(len(tr))).split(50):
            bx, bt = X[tr][i], T[i]
            if blend: bx, bt = blend(bx, bt, rng)
            loss = F.cross_entropy(net(bx), bt); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return (net(X[split]).argmax(1) == y[split]).float().mean().item()

base = [train(seed=s) for s in range(10)]
print(f"baseline, ten seeds: mean {np.mean(base):.1%}, from {min(base):.1%} to {max(base):.1%}")

def compare(a, b):
    """Same seeds in both: look at the difference run by run, with a 95% range"""
    d = np.array(b) - np.array(a); r = np.random.default_rng(0)
    means = d[r.integers(0, len(d), (5000, len(d)))].mean(1)
    lo, hi = np.percentile(means, (2.5, 97.5))
    return f"{d.mean():+.1%} (from {lo:+.1%} to {hi:+.1%}), better in {(d > 0).sum()} of {len(d)}"

mixup = lambda x, t, rng: mix(x, t, 1.0, rng)
ours = [train(mixup, s) for s in range(10)]
print(f"clean labels: {np.mean(base):.1%} -> {np.mean(ours):.1%}, {compare(base, ours)}")

noisy = {}
for share in (0.2, 0.4):
    a, b = ([train(f, s, share) for s in range(10)] for f in (None, mixup))
    noisy[share] = (a, b)
    print(f"{share:.0%} wrong labels: {np.mean(a):.1%} -> {np.mean(b):.1%}, {compare(a, b)}")

def inputs_only(x, t, rng):                                      # blends images, keeps one answer
    lam = max(l := rng.beta(1, 1), 1 - l); other = torch.tensor(rng.permutation(len(x)))
    return lam * x + (1 - lam) * x[other], t

def answers_only(x, t, rng): return x, mixup(x, t, rng)[1]       # softer answers, same images

def plain_noise(x, t, rng): return x + 0.2 * torch.randn_like(x), t

pieces = {"images only": inputs_only, "answers only": answers_only, "random noise": plain_noise}
ablation = {"nothing": noisy[0.4][0], "whole method": noisy[0.4][1]}
ablation |= {name: [train(f, s, 0.4) for s in range(10)] for name, f in pieces.items()}
for name, got in ablation.items(): print(f"{name:13}{np.mean(got):.1%}  spread {np.std(got):.1%}")

lengths = (3, 5, 10, 20, 60)
table = {name: {e: np.mean([train(f, s, 0.4, e, split=va) for s in range(5)]) for e in lengths}
         for name, f in (("baseline", None), ("mixup", mixup))}
for name, row in table.items(): print(f"{name:9}", {e: f"{v:.1%}" for e, v in row.items()})
fair = [[train(f, s, 0.4, max(table[n], key=table[n].get)) for s in range(10)]
        for n, f in (("baseline", None), ("mixup", mixup))]
print(f"each with its best length: {np.mean(fair[0]):.1%} -> {np.mean(fair[1]):.1%}")
print(compare(*fair))

r = np.random.default_rng(0); real, spread, trials = 0.80, 0.015, 4000       # two identical methods
for tries in (1, 5, 20, 50):
    gain = (r.normal(real, spread, (trials, tries)).max(1) - r.normal(real, spread, trials)).mean()
    print(f"best of {tries:2} attempts against a single baseline: {gain:+.1%} from nothing")
