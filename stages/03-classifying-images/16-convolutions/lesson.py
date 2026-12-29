"""Convolutional networks: recognising a thing wherever it is

An ordinary network learns a digit in one corner and no longer recognises it when it moves by two pixels. You build convolution from scratch, which solves the problem with fewer numbers to learn.
https://futureintelligence.space/academy/paths/computer-vision-engineer/convolutions
"""
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
torch.manual_seed(0); torch.set_num_threads(2)

digits = load_digits()                                       # 1,797 handwritten digits, 8 x 8
small = torch.tensor(digits.images, dtype=torch.float32) / 16
label = torch.tensor(digits.target)
order = torch.randperm(len(small), generator=torch.Generator().manual_seed(0))
train, test = order[:1300], order[1300:]

def place(images, row, col, size=20):
    """Put the 8 x 8 digits on a larger black sheet"""
    sheet = torch.zeros(len(images), 1, size, size)
    sheet[:, 0, row:row + 8, col:col + 8] = images
    return sheet

corner = place(small, 1, 1)                                  # always in the top left corner
print("sheets", tuple(corner.shape), "| training on", len(train), "| test on", len(test))

def fit(net, X, y, epochs=30):
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(64):
            loss = F.cross_entropy(net(X[i]), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def accuracy(net, X, y):
    return (net(X).argmax(1) == y).float().mean().item()

dense = nn.Sequential(nn.Flatten(), nn.Linear(400, 64), nn.ReLU(), nn.Linear(64, 10))
fit(dense, corner[train], label[train])
for r, c in ((1, 1), (1, 3), (2, 6), (11, 11)):
    X = place(small[test], r, c)
    print(f"digit at ({r:>2}, {c:>2}): {accuracy(dense, X, label[test]):.1%}")

def conv2d(x, kernels, bias, stride=1, pad=0):
    """x (in, H, W), kernels (out, in, k, k) -> (out, new H, new W)"""
    k = kernels.shape[-1]
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))
    windows = windows[:, ::stride, ::stride]                 # skip positions
    return np.einsum("chwij,ocij->ohw", windows, kernels) + bias[:, None, None]

layer = nn.Conv2d(3, 8, 3, stride=2, padding=1)
x = torch.randn(3, 32, 32)
W, b = layer.weight.detach().numpy(), layer.bias.detach().numpy()
mine = conv2d(x.numpy(), W, b, stride=2, pad=1)
print("same as PyTorch:", np.allclose(mine, layer(x[None])[0].detach().numpy(), atol=1e-5))
print("kernels", W.shape, "| output", mine.shape)

def side(n, k, stride=1, pad=0):
    return (n + 2 * pad - k) // stride + 1

def parameters(inside, outside, k):
    return k * k * inside * outside + outside

print("side 224, kernel 3, pad 1:", side(224, 3, 1, 1), "| with stride 2:", side(224, 3, 2, 1))
print(f"conv 3 -> 64:  {parameters(3, 64, 3):>14,} numbers to learn")
print(f"dense, same input and output: {224 * 224 * 3 * 224 * 224 * 64:,}")

line = torch.tensor([[0, 0, 0, 0, 1.0, 0, 0, 0]])[None]      # a signal with one peak
moved = torch.roll(line, 1, -1)
for name, v in (("peak", line), ("peak moved by one", moved)):
    print(f"{name:<18} max pool: {F.max_pool1d(v, 2)[0, 0].int().tolist()}",
          f"| global: {v.max().item():.0f}")

def receptive_field(layers):
    """How many input pixels one output number can see; layers = [(kernel, stride), ...]"""
    field, jump = 1, 1
    for k, stride in layers:
        field += (k - 1) * jump                              # each step is worth `jump` pixels
        jump *= stride
    return field

def measured(layers):
    """Same thing, asking the gradient which pixels matter"""
    net = nn.Sequential(*[nn.Conv2d(1, 1, k, s, k // 2, bias=False) for k, s in layers])
    for p in net.parameters():
        nn.init.ones_(p)
    img = torch.zeros(1, 1, 65, 65, requires_grad=True)
    out = net(img)
    out[0, 0, out.shape[2] // 2, out.shape[3] // 2].backward()
    return int((img.grad[0, 0].sum(0) > 0).sum())

for name, spec in (("3 layers", [(3, 1)] * 3), ("5 layers", [(3, 1)] * 5),
                   ("5 layers, two with stride 2", [(3, 1), (3, 2), (3, 1), (3, 2), (3, 1)])):
    print(f"{name:<28} formula {receptive_field(spec):>2} | measured {measured(spec):>2}")

torch.manual_seed(0)
cnn = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
    nn.AdaptiveMaxPool2d(1), nn.Flatten(),                   # the strongest answer, wherever it is
    nn.Linear(64, 10))
fit(cnn, corner[train], label[train])
count = lambda net: sum(p.numel() for p in net.parameters())
print(f"numbers to learn: dense {count(dense):,} | convolutional {count(cnn):,}")
for r, c in ((1, 1), (1, 3), (2, 6), (11, 11)):
    X = place(small[test], r, c)
    print(f"digit at ({r:>2}, {c:>2}): dense {accuracy(dense, X, label[test]):6.1%}",
          f"| convolutional {accuracy(cnn, X, label[test]):.1%}")

seven = place(small[test][label[test] == 7][:1], 6, 6)
with torch.no_grad():
    maps = F.relu(cnn[0](seven))[0]                          # what the 16 filters see
print("16 maps of", tuple(maps.shape[1:]))
for i in maps.amax((1, 2)).argsort(descending=True)[:4].tolist():
    r, c = divmod(maps[i].argmax().item(), 20)
    print(f"filter {i:>2} answers most strongly ({maps[i].max():.1f}) at row {r}, column {c}")
print("filter 15 is\n", cnn[0].weight[15, 0].detach().numpy().round(1))
