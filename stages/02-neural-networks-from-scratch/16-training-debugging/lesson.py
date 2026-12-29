"""The network does not learn: how to find the problem

Neural networks break silently: no error, just a mediocre model. You learn six checks to run always in the same order, and test them on five faulty networks.
https://futureintelligence.space/academy/paths/computer-vision-engineer/training-debugging
"""
import math, torch
from sklearn.datasets import load_digits
from torch import nn
torch.manual_seed(0)

digits = load_digits()                                     # 1,797 handwritten digits, 8 x 8 pixels
X = torch.tensor(digits.data, dtype=torch.float32) / 16    # from 0-16 to 0-1
y = torch.tensor(digits.target)
order = torch.randperm(len(X))
X, y = X[order], y[order]
Xtr, ytr, Xva, yva = X[:1200], y[:1200], X[1200:], y[1200:]

for row in Xtr[0].view(8, 8):                              # exactly what the network receives
    print("".join(" .:*#"[int(v * 4)] * 2 for v in row))
print("label:", ytr[0].item(), "  smallest and largest pixel:", X.min().item(), X.max().item())
print("examples per class:", torch.bincount(ytr).tolist())

loss_fn = nn.CrossEntropyLoss()

def network(scale=1.0):
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    with torch.no_grad():
        net[2].weight *= scale                             # scale 1 is what PyTorch does
    return net

print(f"ten classes at random: ln 10 = {math.log(10):.2f}")
for scale in (1, 50):
    print(f"scale {scale:2d}: first loss {loss_fn(network(scale)(Xtr), ytr).item():.2f}")

def memorise(net, x, y, steps=200, lr=1e-2):
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_fn(net(x), y)
        loss.backward()
        optimizer.step()
    return loss.item()

print(f"8 images, healthy network: {memorise(network(), Xtr[:8], ytr[:8]):.4f}")

class WithSoftmax(nn.Module):                              # a classic slip: softmax twice
    def __init__(self):
        super().__init__()
        self.net = network()
    def forward(self, x): return self.net(x).softmax(1)

print(f"8 images, softmax twice:   {memorise(WithSoftmax(), Xtr[:8], ytr[:8]):.4f}")

def deep(activation):
    torch.manual_seed(0)
    layers = [nn.Linear(64, 32), activation()]
    for _ in range(6):
        layers += [nn.Linear(32, 32), activation()]
    return nn.Sequential(*layers, nn.Linear(32, 10))

def gradients(net):
    net.zero_grad()
    loss_fn(net(Xtr[:256]), ytr[:256]).backward()
    return [p.grad.abs().mean().item() for name, p in net.named_parameters() if "weight" in name]

for activation in (nn.Sigmoid, nn.ReLU):
    print(f"{activation.__name__:8s}", " ".join(f"{g:.0e}" for g in gradients(deep(activation))))

def ratios(lr, steps=100):
    net = network()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    for step in range(steps):
        rows = torch.randint(0, 1200, (64,))
        optimizer.zero_grad()
        loss_fn(net(Xtr[rows]), ytr[rows]).backward()
        before = net[0].weight.detach().clone()
        optimizer.step()
    change = (net[0].weight - before).norm() / before.norm()
    return change.item(), loss_fn(net(Xva), yva).item()

print("learning rate   change per step   validation loss")
for lr in (0.0001, 0.01, 0.3, 30):
    change, loss = ratios(lr)
    print(f"{lr:13g}   {change:15.1e}   {loss:15.2f}")

def fit(net, x, y, epochs=60, lr=3e-3, zero=True):
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    curve = []
    for _ in range(epochs):
        for rows in torch.randperm(len(x)).split(64):
            if zero: optimizer.zero_grad()
            loss = loss_fn(net(x[rows]), y[rows])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            curve.append((loss_fn(net(x), y).item(), loss_fn(net(Xva), yva).item()))
    return curve

class Cut(nn.Module):                                      # a detach() in the wrong place
    def __init__(self):
        super().__init__()
        self.net = network()
    def forward(self, x): return self.net[2](torch.relu(self.net[0](x)).detach())

def examine(name, make, answers):
    first = loss_fn(make()(Xtr), answers).item()
    small = memorise(make(), Xtr[:8], answers[:8])
    net = make()
    loss_fn(net(Xtr), answers).backward()
    silent = sum(p.grad is None or not p.grad.any() for p in net.parameters())
    trained = make()
    fit(trained, Xtr, answers, epochs=20)
    hits = (trained(Xva).argmax(1) == yva).float().mean()
    print(f"{name:15s} {first:5.2f}  {small:9.4f}  {silent:14d}  {hits:10.1%}")

print("                first  one batch  silent tensors  validation")
examine("healthy", network, ytr)
examine("bad start", lambda: network(50), ytr)
examine("softmax twice", WithSoftmax, ytr)
examine("detach", Cut, ytr)
examine("shuffled labels", network, ytr[torch.randperm(1200)])

def small(width):
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(64, width), nn.ReLU(), nn.Linear(width, 10))

curves = {"tiny network": fit(small(2), Xtr, ytr, 80),
          "60 images": fit(small(64), Xtr[:60], ytr[:60], 200),
          "all the images": fit(small(64), Xtr, ytr, 80)}
for name, curve in curves.items():
    print(f"{name:15s} training {curve[-1][0]:.3f}  validation {curve[-1][1]:.3f}")
