"""Transfer learning: starting from a network that already knows how to look

You have ten photos for each part to recognise and a network from scratch is wrong one time in four. You reuse a network trained on other images and reach 98%, without collecting anything.
https://futureintelligence.space/academy/paths/computer-vision-engineer/transfer-learning
"""
import copy, time, torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

SIZE = 24
yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
KNOWN = ["square", "disc", "bar -", "bar |", "bar \\", "ring", "half"]
NEW = ["plus", "cross", "corner"]

def part(kind, light=None):
    """A metal part seen from above: any place, size and light, on a noisy belt"""
    r = torch.randint(5, 8, ()).item()
    cy, cx = torch.randint(r, SIZE - r, (2,)).tolist()
    dy, dx = yy - cy, xx - cx
    box, far = (dy.abs() < r) & (dx.abs() < r), dy ** 2 + dx ** 2
    flat, tall = dy.abs() < 2, dx.abs() < 2
    down, up = (dy - dx).abs() < 2, (dy + dx).abs() < 2
    shape = {"square": box, "disc": far < r * r, "bar -": box & flat, "bar |": box & tall,
             "bar \\": box & down, "ring": (far < r * r) & (far > (r - 2) ** 2),
             "half": box & (dy > 0), "plus": box & (flat | tall), "cross": box & (down | up),
             "corner": box & (dy > dx)}[kind]
    light = 0.8 + 0.4 * torch.rand(()) if light is None else light
    return (torch.randn(SIZE, SIZE) * 0.5 + shape * light)[None]

def album(kinds, each):
    x = torch.stack([part(k) for k in kinds for _ in range(each)])
    return x, torch.arange(len(kinds)).repeat_interleave(each)

X_known, y_known = album(KNOWN, 500)                             # many photos of old parts
X_test, y_test = album(NEW, 300)                                 # the parts we care about
print("old parts:", len(X_known), "photos | new parts:", 3 * 10, "photos to learn from")

def step(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())

def backbone():
    """Photo in, 64 numbers out"""
    return nn.Sequential(step(1, 16), nn.MaxPool2d(2), step(16, 32), nn.MaxPool2d(2),
                         step(32, 64), nn.AdaptiveMaxPool2d(1), nn.Flatten())

def fit(net, X, y, groups, steps):
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    for _ in range(steps):
        i = torch.randint(0, len(X), (min(64, len(X)),))
        loss = F.cross_entropy(net(X[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def accuracy(net, X, y):
    return (net(X).argmax(1) == y).float().mean().item()

big = nn.Sequential(backbone(), nn.Linear(64, 7))
fit(big, X_known, y_known, [{"params": big.parameters(), "lr": 3e-3}], 900)
pretrained = big[0]
print(f"on the old parts: {accuracy(big, *album(KNOWN, 100)):.1%}")

def few(each, seed):
    torch.manual_seed(seed)
    return album(NEW, each)

def from_scratch(X, y, steps=200):
    net = nn.Sequential(backbone(), nn.Linear(64, 3))
    return fit(net, X, y, [{"params": net.parameters(), "lr": 3e-3}], steps)

def average(method, each=10, runs=5):
    """Five draws of the few photos: one alone could be lucky"""
    marks = [accuracy(method(*few(each, seed)), X_test, y_test) for seed in range(runs)]
    return f"{sum(marks) / runs:.1%} (from {min(marks):.0%} to {max(marks):.0%})"

print("from scratch:", average(from_scratch))

def frozen_features(X, y, steps=300):
    """The backbone only translates photos into numbers; we train one linear layer"""
    with torch.no_grad():
        vectors = pretrained(X)                                  # once, not at every step
    head = nn.Linear(64, 3)
    fit(head, vectors, y, [{"params": head.parameters(), "lr": 1e-2}], steps)
    return nn.Sequential(pretrained, head).eval()

X_few, y_few = few(10, 0)
print("shape of the vectors:", tuple(pretrained(X_few).shape))
print("frozen features:", average(frozen_features))

def fine_tuned(X, y, slow=3e-4, steps=200):
    """Start from the frozen version, then let the backbone move too, but slowly"""
    head = copy.deepcopy(frozen_features(X, y)[1])
    net = nn.Sequential(copy.deepcopy(pretrained), head)
    return fit(net.train(), X, y, [{"params": net[0].parameters(), "lr": slow},
                                   {"params": head.parameters(), "lr": 3e-3}], steps)

print("fine-tuned, backbone at 0.0003:", average(fine_tuned))
print("fine-tuned, backbone at 0.03:  ", average(lambda X, y: fine_tuned(X, y, slow=3e-2)))

print("photos per part    from scratch   frozen features   fine-tuned")
for each in (3, 10, 30, 100):
    methods = (from_scratch, frozen_features, fine_tuned)
    marks = [average(m, each, runs=2).split()[0] for m in methods]
    print(f"{each:>15} {marks[0]:>15} {marks[1]:>17} {marks[2]:>12}")

net = copy.deepcopy(big)
for p in net.parameters():
    p.requires_grad = False                                      # "frozen"...
before = accuracy(net.eval(), X_known, y_known)
net.train()                                                      # ...but still in training mode
with torch.no_grad():
    for _ in range(100):
        net(X_test[torch.randint(0, 900, (64,))] * 0.1)          # dark photos go by
print(f"same weights: {before:.1%} before, {accuracy(net.eval(), X_known, y_known):.1%} after")

def shortcut_album(each, linked):
    """Photos of two parts; if `linked`, all the crosses were taken in stronger light"""
    x, y = [], []
    for k, name in enumerate(("plus", "cross")):
        for _ in range(each):
            strong = k == 1 if linked else torch.rand(()) < 0.5
            x.append(part(name, light=1.0) + (0.5 if strong else 0.0))
            y.append(k)
    return torch.stack(x), torch.tensor(y)

torch.manual_seed(0)
model = frozen_features(*shortcut_album(30, linked=True))
print(f"test taken like the training: {accuracy(model, *shortcut_album(200, linked=True)):.1%}")
print(f"light no longer linked to it: {accuracy(model, *shortcut_album(200, linked=False)):.1%}")
