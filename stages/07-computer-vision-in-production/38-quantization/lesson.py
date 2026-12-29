"""Quantization: smaller models

A model that takes 16 GB can fit in 4, almost without losing quality. You see how millions of weights are rounded, why a single number can ruin everything and how to remedy it.
https://futureintelligence.space/academy/paths/computer-vision-engineer/quantization
"""
def gigabytes(billions, bits): return billions * bits / 8

print("billions of weights   16 bit    8 bit    4 bit")
for size in (1, 8, 32, 70):
    print(f"{size:12d}         " + " ".join(f"{gigabytes(size, b):5.1f} GB" for b in (16, 8, 4)))

import numpy as np

w = np.array([0.31, -0.70, 0.02, 0.55, -0.12])
top = 7                                          # with 4 bits, integers from -7 to 7
scale = np.abs(w).max() / top
q = np.round(w / scale).astype(int)
print("scale    ", round(scale, 3))
print("weights  ", w)
print("integers ", q)
print("back     ", (q * scale).round(2))
print("error    ", (q * scale - w).round(2), " at most", round(scale / 2, 2))

rng = np.random.default_rng(0)

def quantize(w, bits, axis=None):
    """One scale for everything (axis None) or per row (axis 1). Returns the rounded weights."""
    top = 2 ** (bits - 1) - 1
    peak = np.abs(w).max(axis=axis, keepdims=axis is not None)
    scale = np.where(peak == 0, 1, peak) / top
    return np.clip(np.round(w / scale), -top, top) * scale

def error(w, w_hat): return np.linalg.norm(w - w_hat) / np.linalg.norm(w)

weights = rng.normal(0, 0.05, (256, 256))
for bits in (8, 6, 4, 3, 2):
    levels = len(np.unique(quantize(weights, bits)))
    print(f"{bits} bits: {levels:3d} levels, error {error(weights, quantize(weights, bits)):6.1%}")

def grouped(w, bits, size=32):                   # one scale for every 32 weights in a row
    return quantize(w.reshape(-1, size), bits, axis=1).reshape(w.shape)

loud = weights.copy()
loud[7] *= 40                                    # one row with values 40 times larger
quiet = np.arange(256) != 7                      # we look at the error on the other 255
print("error on the 255 normal rows    one scale   one per row   one per 32 weights")
for bits in (8, 4):
    got = [error(loud[quiet], f(loud, bits)[quiet])
           for f in (quantize, lambda w, b: quantize(w, b, axis=1), grouped)]
    print(f"{bits} bits                          " + "      ".join(f"{e:7.1%}" for e in got))
for size in (32, 128):
    print(f"a 16-bit scale every {size} weights costs {16 / size:.2f} extra bits each")

def affine(x, bits=8):
    """Asymmetric: from minimum to maximum. The zero point is the integer that stands for 0."""
    low, high = min(x.min(), 0), max(x.max(), 0)
    scale = (high - low) / (2 ** bits - 1)
    zero = round(-low / scale)
    return (np.clip(np.round(x / scale) + zero, 0, 2 ** bits - 1) - zero) * scale

activations = np.maximum(rng.normal(0, 1, 100_000), 0)      # after a ReLU: never negative
print(f"symmetric  {error(activations, quantize(activations, 8)):.2%}")
print(f"asymmetric {error(activations, affine(activations)):.2%}")
night, day = activations * 3, activations                   # calibrated on day, used on night
limit = day.max()
print(f"calibrated on the wrong data: {np.mean(night > limit):.1%} of the values are cut off, "
      f"error {error(night, np.minimum(night, limit)):.0%}")

import torch
from sklearn.datasets import load_digits
from torch import nn
torch.manual_seed(0)

X, y = load_digits(return_X_y=True)              # 1,797 handwritten digits, 8x8 pixels
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
order = torch.randperm(len(X)); train, test = order[:1200], order[1200:]

net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
opt = torch.optim.Adam(net.parameters(), lr=0.01)
for _ in range(300):
    loss = nn.functional.cross_entropy(net(X[train]), y[train])
    opt.zero_grad(); loss.backward(); opt.step()

def accuracy(weights):
    hidden = torch.relu(X[test] @ weights[0].T + net[0].bias)
    return ((hidden @ weights[1].T + net[2].bias).argmax(1) == y[test]).float().mean().item()

trained = [net[0].weight.detach(), net[2].weight.detach()]
print(f"original: {accuracy(trained):.1%}")
for bits in (8, 4, 3, 2):
    small = [torch.tensor(quantize(w.numpy(), bits, axis=1), dtype=torch.float32) for w in trained]
    print(f"{bits} bits:   {accuracy(small):.1%}")

def fake_quant(w, bits):
    """Rounded going forward; going back, the gradient passes as if we had not rounded."""
    top = 2 ** (bits - 1) - 1
    scale = w.detach().abs().max(dim=1, keepdim=True).values / top
    rounded = torch.clamp(torch.round(w / scale), -top, top) * scale
    return w + (rounded - w).detach()

aware = [w.clone().requires_grad_() for w in trained]
opt = torch.optim.Adam(aware, lr=0.002)
for _ in range(300):
    hidden = torch.relu(X[train] @ fake_quant(aware[0], 2).T + net[0].bias.detach())
    out = hidden @ fake_quant(aware[1], 2).T + net[2].bias.detach()
    loss = nn.functional.cross_entropy(out, y[train])
    opt.zero_grad(); loss.backward(); opt.step()

after = [fake_quant(w, 2).detach() for w in aware]
left = np.unique(after[0][0].numpy().round(2))
print("values left in the first row:", left)
print(f"2 bits, rounded after training:   {accuracy(small):.1%}")
print(f"2 bits, rounding during training: {accuracy(after):.1%}")
