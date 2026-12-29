"""Segmentation: an answer for every pixel

A box around a crack does not say how long it is. You build a U-Net that follows it pixel by pixel, measure it with Dice and turn the mask into lengths, areas and counts.
https://futureintelligence.space/academy/paths/computer-vision-engineer/segmentation
"""
import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

def overlap(guess, real):
    """Dice and IoU of two masks made of 0 and 1"""
    both = (guess * real).sum()
    return 2 * both / (guess.sum() + real.sum()), both / torch.maximum(guess, real).sum()

real = torch.zeros(10, 10); real[4:6, 1:9] = 1                   # a crack of 16 pixels
shifted = torch.zeros(10, 10); shifted[5:7, 1:9] = 1             # the right shape, one row lower
nothing = torch.zeros(10, 10)
for name, m in (("shifted by a row", shifted), ("nothing at all", nothing)):
    dice, iou = overlap(m, real)
    print(f"{name:<17} accuracy {(m == real).float().mean():.0%} | Dice {dice:.2f} | IoU {iou:.2f}")

SIZE = 64
def photos(n):
    """Noisy walls with a thin, wandering crack, and the mask that marks it"""
    x, mask = torch.randn(n, 1, SIZE, SIZE) * 0.5, torch.zeros(n, 1, SIZE, SIZE)
    for i in range(n):
        row = torch.randint(8, SIZE - 8, ()).item()
        for c in range(torch.randint(0, 20, ()).item(), torch.randint(40, SIZE, ()).item()):
            mask[i, 0, row:row + 2, c] = 1                       # two pixels thick
            row = min(max(row + torch.randint(-1, 2, ()).item(), 0), SIZE - 2)
    return x + 1.1 * mask, mask

X, M = photos(400)
Xt, Mt = photos(100)
print(f"cracks cover {M.mean():.1%} of the pixels")
print(f"answering 'no crack' everywhere: accuracy {1 - Mt.mean():.1%}, Dice 0")

def two(a, b):
    layer = lambda i, o: [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
    return nn.Sequential(*layer(a, b), *layer(b, b))

class UNet(nn.Module):
    def __init__(self, c=12, bridges=True):
        super().__init__()
        self.bridges, k = bridges, 2 if bridges else 1
        self.down1, self.down2, self.bottom = two(1, c), two(c, 2 * c), two(2 * c, 4 * c)
        self.less2, self.less1 = nn.Conv2d(4 * c, 2 * c, 1), nn.Conv2d(2 * c, c, 1)
        self.up2, self.up1 = two(k * 2 * c, 2 * c), two(k * c, c)
        self.last = nn.Conv2d(c, 1, 1)                           # one number per pixel

    def forward(self, x, show=False):
        a = self.down1(x)                                        # full size, fine details
        b = self.down2(F.max_pool2d(a, 2))                       # half
        h = self.bottom(F.max_pool2d(b, 2))                      # a quarter: sees far
        if show: print("going down:", *(tuple(t.shape[1:]) for t in (a, b, h)))
        grow = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear")
        join = lambda t, old: torch.cat([t, old], 1) if self.bridges else t
        h = self.up2(join(self.less2(grow(h)), b))
        h = self.up1(join(self.less1(grow(h)), a))
        if show: print("coming up: ", tuple(h.shape[1:]))
        return self.last(h)

print("answer:    ", tuple(UNet()(X[:1], show=True).shape[1:]))

def dice_loss(out, mask):
    p, axes = out.sigmoid(), (1, 2, 3)
    return 1 - ((2 * (p * mask).sum(axes) + 1) / (p.sum(axes) + mask.sum(axes) + 1)).mean()

def train(bridges=True, dice=True, epochs=5):
    torch.manual_seed(1)
    net = UNet(bridges=bridges)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(16):
            out = net(X[i])
            loss = F.binary_cross_entropy_with_logits(out, M[i])
            if dice: loss = loss + dice_loss(out, M[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def masks(net, x=Xt): return (net(x) > 0).float()                # above 50% it is crack

nets = {"without bridges": train(bridges=False), "with bridges": train(),
        "no Dice loss": train(dice=False)}
for name, net in nets.items():
    dice, iou = overlap(masks(net), Mt)
    print(f"{name:<16} Dice {dice:.3f} | IoU {iou:.3f}")

nothing = torch.full_like(Mt, -4.0)                              # "crack: 2%" for every pixel
half = torch.where(Mt * (torch.arange(SIZE) < 32) > 0, 4.0, -4.0)   # sure, but only on the left
for name, out in (("nothing anywhere", nothing), ("half of the crack", half)):
    ce = F.binary_cross_entropy_with_logits(out, Mt)
    print(f"{name:<18} cross-entropy {ce:.2f} | Dice loss {dice_loss(out, Mt):.2f}")

found = masks(nets["with bridges"])
length = lambda m: m.amax(2).sum(-1)[:, 0]                       # columns touched by the crack
off = (length(found) - length(Mt)).abs() / length(Mt)
print(f"length: on average {length(Mt).mean():.0f} pixels, typical error {off.median():.1%}")

yy, xx = np.mgrid[:60, :90]
cells = [(22, 20, 13), (22, 42, 13), (40, 72, 11)]               # row, column, radius
together = np.any([(yy - r) ** 2 + (xx - c) ** 2 < q ** 2 for r, c, q in cells], 0)
print("groups of connected pixels:", ndimage.label(together)[1])

depth = ndimage.distance_transform_edt(together)                 # distance from the nearest edge
cores, n = ndimage.label(depth > 0.7 * depth.max())
print("cores far from the edge:   ", n)
nearest = ndimage.distance_transform_edt(cores == 0, return_indices=True)[1]
separate = cores[tuple(nearest)] * together                      # each pixel to its nearest core
print("pixels per cell:", np.bincount(separate.ravel())[1:].tolist())
