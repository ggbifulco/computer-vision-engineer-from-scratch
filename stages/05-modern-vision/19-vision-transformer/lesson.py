"""Vision Transformer

An image as a sequence of patches: what you gain and what you pay.
https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-transformer
"""
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits

d = load_digits(); X = torch.tensor(d.images / 16, dtype=torch.float32)[:, None]; y = torch.tensor(d.target)
torch.manual_seed(0); perm = torch.randperm(len(X)); tr, te = perm[:1400], perm[1400:]

class ViT(nn.Module):
    def __init__(self, size=8, patch=2, dim=64, depth=3, heads=4, classes=10, use_pos=True):
        super().__init__()
        n = (size // patch) ** 2
        self.patch = nn.Conv2d(1, dim, patch, stride=patch)          # cut and project in one operation
        self.pos = nn.Parameter(torch.randn(1, n, dim) * 0.02) if use_pos else None
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))

    def tokens(self, x, order=None):
        t = self.patch(x).flatten(2).transpose(1, 2)                 # (batch, patches, dim)
        if order is not None: t = t[:, order]                        # shuffle the content of the patches
        return t if self.pos is None else t + self.pos

    def forward(self, x, order=None): return self.head(self.blocks(self.tokens(x, order)).mean(1))

print("tokens for an 8x8 image, patch 2:", ViT().tokens(X[:1]).shape[1])
order = torch.randperm(16)
for use_pos in (True, False):
    torch.manual_seed(1); m = ViT(use_pos=use_pos); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.05)
    for epoch in range(25):
        for i in tr[torch.randperm(len(tr))].split(64):
            loss = F.cross_entropy(m(X[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.inference_mode():
        acc = lambda o=None: (m(X[te], o).argmax(1) == y[te]).float().mean().item()
        print(f"positions={use_pos!s:5}  accuracy {acc():.1%}   with shuffled patches {acc(order):.1%}")

for side in (224, 448, 896):
    n = (side // 16) ** 2; print(f"{side}px -> {n} tokens, {n * n / 1e6:.2f}M attention entries per head")
