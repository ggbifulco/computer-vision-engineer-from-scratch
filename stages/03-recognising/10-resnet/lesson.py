"""ResNet: how to go deep

Residual blocks, batch norm and the skeleton of a modern CNN.
https://futureintelligence.space/academy/paths/computer-vision-engineer/resnet
"""
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0)

class Block(nn.Module):
    def __init__(self, cin, cout, stride=1, residual=True):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.n1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.n2 = nn.BatchNorm2d(cout)
        self.residual = residual
        # when the shape changes, a 1x1 conv adapts the shortcut
        self.short = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
    def forward(self, x):
        y = self.n2(self.c2(F.relu(self.n1(self.c1(x)))))
        return F.relu(y + self.short(x)) if self.residual else F.relu(y)

def shapes(n, size=24):
    """Class 0: horizontal bar, 1: vertical bar, 2: square. Random position, brightness and noise."""
    x, y = torch.randn(n, 1, size, size) * 0.4, torch.randint(0, 3, (n,))
    for i in range(n):
        h, w = [(3, 12), (12, 3), (7, 7)][y[i]]
        r, c = torch.randint(0, size - h, ()).item(), torch.randint(0, size - w, ()).item()
        x[i, 0, r:r + h, c:c + w] += 1 + torch.rand(())
    return x, y

for residual in (False, True):
    deep = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1), *[Block(16, 16, residual=residual) for _ in range(25)])
    deep(shapes(16)[0]).square().mean().backward()
    first, last = deep[1].c1.weight.grad.norm(), deep[-1].c1.weight.grad.norm()
    print(f"50 layers, residual={residual!s:5}: gradient first block / last block = {first / last:.1e}")

net = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
                    Block(16, 16), Block(16, 32, 2), Block(32, 64, 2),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 3))
X, y = shapes(1500); Xt, yt = shapes(500)
opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
for epoch in range(4):
    net.train()
    for i in torch.randperm(1500).split(64):
        loss = F.cross_entropy(net(X[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.inference_mode(): print(f"epoch {epoch}: test accuracy {(net(Xt).argmax(1) == yt).float().mean():.1%}")
