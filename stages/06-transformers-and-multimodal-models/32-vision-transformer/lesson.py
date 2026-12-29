"""Vision Transformer: reading a photo like a sentence

You cut a photo into small squares, line them up and give them to the transformer used for text. You build it, discover that without positions it does not know where the pieces are and understand when a CNN is still the better choice.
https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-transformer
"""
import numpy as np
import torch
from sklearn.datasets import load_digits, load_sample_image
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

def cut(x, p):
    """(photos, channels, height, width) -> (photos, patches, numbers in a patch)"""
    b, c, h, w = x.shape
    x = x.reshape(b, c, h // p, p, w // p, p)                    # rows and columns of patches
    return x.permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * p * p)

photo = torch.tensor(load_sample_image("flower.jpg")[:384, 130:514] / 255).float()
photo = F.interpolate(photo.permute(2, 0, 1)[None], size=(224, 224), mode="area")
patches = cut(photo, 16)
print("photo:", tuple(photo.shape), "-> patches:", tuple(patches.shape))
print("first patch, average colour:", (patches[0, 0].view(3, -1).mean(1) * 255).int().tolist())

class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.look = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.think = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        q = self.n1(x)
        x = x + self.look(q, q, q, need_weights=False)[0]        # no mask: everyone sees everyone
        return x + self.think(self.n2(x))

class ViT(nn.Module):
    def __init__(self, size=8, patch=2, channels=1, dim=64, depth=3, heads=4, classes=10,
                 places=True):
        super().__init__()
        self.patch, self.n = patch, (size // patch) ** 2
        self.enter = nn.Linear(channels * patch * patch, dim)    # a patch becomes a token
        self.places = nn.Parameter(torch.randn(1, self.n, dim) * 0.02) if places else 0
        self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))

    def forward(self, x, order=None):
        t = cut(x, self.patch)
        if order is not None: t = t[:, order]                    # shuffle the pieces, as a test
        return self.out(self.blocks(self.enter(t) + self.places).mean(1))

net = ViT()
print("patches of a digit:", net.n, "| answer:", tuple(net(torch.zeros(1, 1, 8, 8)).shape))
big = ViT(224, 16, 3, dim=384, depth=12, heads=6, classes=1000)
weights = sum(p.numel() for p in big.parameters())
print(f"ViT-Small for 224 x 224 photos: {weights / 1e6:.1f} million weights")

digits = load_digits()
X, y = torch.tensor(digits.images / 16).float()[:, None], torch.tensor(digits.target)
mix = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
train, test = mix[:1400], mix[1400:]

def fit(net, idx, steps=600):
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)     # with warm-up
    for _ in range(steps):
        i = idx[torch.randint(len(idx), (64,))]
        loss = F.cross_entropy(net(X[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step(); plan.step()
    return net.eval()

@torch.no_grad()
def accuracy(net, **kw): return (net(X[test], **kw).argmax(1) == y[test]).float().mean()

order = torch.randperm(16)
nets = {}
for places in (True, False):
    torch.manual_seed(1)
    net = nets[places] = fit(ViT(places=places), train)
    print(f"positions {places!s:<5} accuracy {accuracy(net):.1%}",
          f"| with shuffled patches {accuracy(net, order=order):.1%}")

def cnn():
    layer = lambda a, b: [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU()]
    return nn.Sequential(*layer(1, 32), *layer(32, 64), nn.MaxPool2d(2), *layer(64, 96),
                         nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(384, 10))

size = lambda net: sum(p.numel() for p in net.parameters())
print(f"weights: ViT {size(ViT()):,}, CNN {size(cnn()):,}")
curve = {}
for n in (50, 200, 1400):
    row = []
    for make in (ViT, cnn):
        got = []
        for seed in range(2):
            torch.manual_seed(seed)
            some = train[torch.randperm(len(train))[:n]]
            got.append(accuracy(fit(make(), some, 300)).item())
        row.append(np.mean(got))
    curve[n] = row
    print(f"{n:>5} photos: ViT {row[0]:.1%} | CNN {row[1]:.1%}")

for side, p in ((224, 16), (448, 16), (896, 16), (224, 8)):
    n = (side // p) ** 2
    print(f"photo {side}, patch {p:>2}: {n:>5,} tokens, {n * n / 1e6:>5.2f} million comparisons")

net = nets[True]
larger = F.interpolate(X[test], scale_factor=1.5, mode="bilinear")               # 12 x 12 digits
grid = net.places.detach().reshape(1, 4, 4, -1).permute(0, 3, 1, 2)
stretched = F.interpolate(grid, size=(6, 6), mode="bicubic").permute(0, 2, 3, 1).reshape(1, 36, -1)
wrong = torch.cat([net.places.detach(), torch.zeros(1, 20, 64)], 1)              # just add zeros

@torch.no_grad()
def with_places(places):
    t = net.enter(cut(larger, 2)) + places
    return (net.out(net.blocks(t).mean(1)).argmax(1) == y[test]).float().mean()

print(f"larger digits, 36 tokens: positions stretched {with_places(stretched):.1%}",
      f"| padded with zeros {with_places(wrong):.1%}")
