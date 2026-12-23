"""Segmentation with U-Net

A label for every pixel: encoder, decoder, skip connections and Dice.
https://futureintelligence.space/academy/paths/computer-vision-engineer/segmentation
"""
import torch
from torch import nn
from torch.nn import functional as F

def cracks(n, S=48):
    x, m = torch.randn(n, 1, S, S) * 0.5, torch.zeros(n, 1, S, S)
    for i in range(n):
        r, c = torch.randint(8, S - 8, ()).item(), 0
        while c < S:                                                  # a wandering line, two pixels thick
            m[i, 0, r:r + 2, c] = 1; c += 1
            r = min(max(r + torch.randint(-1, 2, ()).item(), 0), S - 2)
    return x + 1.2 * m, m

block = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, 1, 1), nn.BatchNorm2d(b), nn.ReLU(),
                                   nn.Conv2d(b, b, 3, 1, 1), nn.BatchNorm2d(b), nn.ReLU())
class UNet(nn.Module):
    def __init__(self, c=12, skip=True):
        super().__init__(); self.skip = skip; k = 2 if skip else 1
        self.d1, self.d2, self.mid = block(1, c), block(c, 2 * c), block(2 * c, 4 * c)
        self.r2, self.r1 = nn.Conv2d(4 * c, 2 * c, 1), nn.Conv2d(2 * c, c, 1)
        self.u2, self.u1, self.out = block(k * 2 * c, 2 * c), block(k * c, c), nn.Conv2d(c, 1, 1)
    def forward(self, x):
        a = self.d1(x); b = self.d2(F.max_pool2d(a, 2)); h = self.mid(F.max_pool2d(b, 2))
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear")     # smoother than transposed convs
        join = lambda t, s: torch.cat([t, s], 1) if self.skip else t
        h = self.u2(join(self.r2(up(h)), b))
        return self.out(self.u1(join(self.r1(up(h)), a)))

def dice_loss(logits, m):
    p = logits.sigmoid(); s = (1, 2, 3)
    return 1 - ((2 * (p * m).sum(s) + 1) / (p.sum(s) + m.sum(s) + 1)).mean()

torch.manual_seed(0)
X, M = cracks(400); Xt, Mt = cracks(100)
print(f"cracks cover {M.mean():.1%} of the pixels: predicting 'nothing' scores {1 - Mt.mean():.1%} accuracy and Dice 0")
for skip in (False, True):
    torch.manual_seed(1); net = UNet(skip=skip); opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for epoch in range(8):
        for i in torch.randperm(len(X)).split(16):
            z = net(X[i]); loss = F.binary_cross_entropy_with_logits(z, M[i]) + dice_loss(z, M[i])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.inference_mode(): p = (net(Xt) > 0).float()
    inter = (p * Mt).sum(); print(f"skip={skip!s:5}  Dice {2 * inter / (p.sum() + Mt.sum()):.3f}  IoU {inter / ((p + Mt) > 0).sum():.3f}")
