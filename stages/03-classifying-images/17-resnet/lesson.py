"""ResNet: how to train very deep networks

You add layers to a network and instead of improving it gets worse, even on the photos it studied. You find out why, and the line of code that solved the problem: x + f(x).
https://futureintelligence.space/academy/paths/computer-vision-engineer/resnet
"""
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

SIZE = 24
yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
NAMES = ["yield", "danger", "stop", "no entry", "priority"]

def sign(kind):
    """One road sign, a little moved, resized, faded and noisy"""
    r = 7 + 3 * torch.rand(())
    cy, cx = SIZE / 2 + 4 * (torch.rand(2) - 0.5)
    y, x = (yy - cy) / r, (xx - cx) / r
    up = (y < 0.8) & (y > 2.2 * x.abs() - 1)                     # triangle, point up
    down = (-y < 0.8) & (-y > 2.2 * x.abs() - 1)
    eight = (x.abs() < 0.9) & (y.abs() < 0.9) & (x.abs() + y.abs() < 1.27)
    disc, bar = x ** 2 + y ** 2 < 0.9, (y.abs() < 0.2) & (x.abs() < 0.65)
    letters = (y.abs() < 0.3) & (x.abs() < 0.7) & (((x + 0.7) / 0.2).floor() % 2 == 0)
    shape = [down, up, eight, disc, x.abs() + y.abs() < 1][kind]
    inner = [(-y < 0.55) & (-y > 2.2 * x.abs() - 0.5), (y < 0.55) & (y > 2.2 * x.abs() - 0.5),
             letters, bar, x.abs() + y.abs() < 0.6][kind]
    red = torch.tensor([0.8, 0.1, 0.1]); white = torch.tensor([0.9, 0.9, 0.9])
    img = torch.rand(3)[:, None, None] * torch.ones(3, SIZE, SIZE)          # any background
    img = torch.where(shape, (white if kind == 4 else red)[:, None, None], img)
    fill = torch.tensor([0.9, 0.75, 0.1]) if kind == 4 else white
    img = torch.where(inner, fill[:, None, None], img)
    return img * (0.3 + 0.9 * torch.rand(())) + 0.15 * torch.randn(3, SIZE, SIZE)

def album(n):
    y = torch.randint(0, 5, (n,))
    return torch.stack([sign(k) for k in y.tolist()]), y

X, y = album(2000)
X_test, y_test = album(1000)
print("photos", tuple(X.shape), "| signs", NAMES)

def batch_norm(x, gamma, beta, eps=1e-5):
    """x (photos, channels, H, W): bring each channel to mean 0 and spread 1, then let it move"""
    mean = x.mean((0, 2, 3), keepdim=True)
    var = x.var((0, 2, 3), keepdim=True, unbiased=False)
    return gamma * (x - mean) / torch.sqrt(var + eps) + beta

wild = 50 * torch.randn(16, 4, 12, 12) + 200                     # numbers far too large
calm = batch_norm(wild, 1.0, 0.0)
print(f"before: mean {wild.mean():.0f}, spread {wild.std():.0f}")
print(f"after:  mean {abs(calm.mean()):.0f}, spread {calm.std():.0f}")
print("same as PyTorch:", torch.allclose(calm, nn.BatchNorm2d(4)(wild), atol=1e-4))

class Block(nn.Module):
    """Two convolutions, with or without the shortcut"""
    def __init__(self, inside, outside, stride=1, shortcut=True):
        super().__init__()
        self.conv1 = nn.Conv2d(inside, outside, 3, stride, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(outside)
        self.conv2 = nn.Conv2d(outside, outside, 3, 1, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(outside)
        self.shortcut = shortcut
        self.adapt = nn.Identity()
        if shortcut and (stride != 1 or inside != outside):      # x and f(x) must have one shape
            self.adapt = nn.Sequential(nn.Conv2d(inside, outside, 1, stride, bias=False),
                                       nn.BatchNorm2d(outside))

    def forward(self, x):
        f = self.norm2(self.conv2(F.relu(self.norm1(self.conv1(x)))))
        return F.relu(self.adapt(x) + f) if self.shortcut else F.relu(f)

def tower(depth, shortcut, width=16):
    """A network with `depth` layers, all of the same width"""
    start = [nn.Conv2d(3, width, 3, 2, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
    blocks = [Block(width, width, shortcut=shortcut) for _ in range((depth - 2) // 2)]
    return nn.Sequential(*start, *blocks,
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, 5))

def train(net, epochs=6, lr=3e-3):
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    for _ in range(epochs):
        net.train()
        for i in torch.randperm(len(X)).split(64):
            loss = F.cross_entropy(net(X[i]), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def accuracy(net, X, y):
    return (net(X).argmax(1) == y).float().mean().item()

def compare(shortcut, depths=(6, 18, 34)):
    for depth in depths:
        torch.manual_seed(0)
        net = train(tower(depth, shortcut))
        print(f"{depth:>2} layers | training {accuracy(net, X, y):.0%}",
              f"| test {accuracy(net, X_test, y_test):.0%}")

compare(shortcut=False)

compare(shortcut=True)

def signal(shortcut, depth=34):
    """How strongly the first block hears the error, compared with the last one"""
    torch.manual_seed(0)
    net = tower(depth, shortcut)
    F.cross_entropy(net(X[:64]), y[:64]).backward()
    blocks = [m for m in net if isinstance(m, Block)]
    return [m.conv1.weight.grad.norm().item() for m in blocks]

for shortcut in (False, True):
    g = signal(shortcut)
    print(f"shortcut {shortcut!s:<5} | gradient: first block {g[0]:.3f}, last {g[-1]:.3f}",
          f"| ratio {g[0] / g[-1]:.0f}")

lazy = Block(16, 16)
nn.init.zeros_(lazy.norm2.weight)                                # f(x) = 0
x = torch.rand(2, 16, 12, 12)
print("a block that has learned nothing passes x through:", torch.equal(lazy(x), x))

def resnet(widths=(16, 32, 64), blocks=2):
    layers = [nn.Conv2d(3, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU()]
    inside = widths[0]
    for stage, width in enumerate(widths):
        for b in range(blocks):
            stride = 2 if stage > 0 and b == 0 else 1            # each new stage halves the side
            layers.append(Block(inside, width, stride))
            inside = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(inside, 5))

torch.manual_seed(0)
net = resnet()
x = X[:1]
for layer in net:
    x = layer(x)
    if isinstance(layer, (Block, nn.Linear)):
        print(f"{type(layer).__name__:<7}{tuple(x.shape[1:])}")
print(f"{sum(p.numel() for p in net.parameters()):,} numbers to learn")

train(net)
print(f"training {accuracy(net, X, y):.1%} | test {accuracy(net, X_test, y_test):.1%}")
with torch.no_grad():
    guess = net(X_test).argmax(1)
for k, name in enumerate(NAMES):
    mine = y_test == k
    wrong = guess[mine & (guess != y_test)]
    worst = NAMES[wrong.mode().values] if len(wrong) else "nothing"
    print(f"{name:<9} right {(guess[mine] == k).float().mean():6.1%} | mostly taken for {worst}")

@torch.no_grad()
def one_sign_at_a_time(net):
    """Photos arrive as in a video: 16 frames in a row of the same sign"""
    right = [(net(X_test[y_test == k][:16]).argmax(1) == k).float() for k in range(5)]
    return torch.cat(right).mean().item()

state = {name: value.clone() for name, value in net.state_dict().items()}
net.eval()
print(f"eval():  {one_sign_at_a_time(net):.0%} right")
net.train()
print(f"train(): {one_sign_at_a_time(net):.0%} right, same weights and same photos")
net.load_state_dict(state)                                       # it had even changed the averages
net.eval()
