"""CLIP and open-vocabulary vision

Images and text in one space: classifying without examples.
https://futureintelligence.space/academy/paths/computer-vision-engineer/clip-open-vocabulary
"""
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0)

COLORS = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1), "yellow": (1, 1, 0)}
SHAPES = ["square", "circle", "cross"]
words = {w: i for i, w in enumerate(["a", *COLORS, *SHAPES])}
S = 24; yy, xx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")

def draw(color, shape):
    r = torch.randint(5, 8, ()).item(); cy, cx = torch.randint(r, S - r, (2,)).tolist()
    dy, dx = (yy - cy).abs(), (xx - cx).abs()
    m = {"square": (dy < r) & (dx < r), "circle": dy ** 2 + dx ** 2 < r * r,
         "cross": ((dy < 2) & (dx < r)) | ((dx < 2) & (dy < r))}[shape]
    return torch.randn(3, S, S) * 0.15 + m * torch.tensor(COLORS[color]).float()[:, None, None]

encode = lambda c, s: torch.tensor([words["a"], words[c], words[s]])
pairs = [(c, s) for c in COLORS for s in SHAPES]
HELD_OUT = ("yellow", "cross")                                  # never shown during training
seen = [p for p in pairs if p != HELD_OUT]

conv = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.GroupNorm(8, b), nn.ReLU())
image_enc = nn.Sequential(conv(3, 32), conv(32, 64), conv(64, 64), nn.Flatten(), nn.Linear(64 * 9, 32))
text_enc = nn.Sequential(nn.Embedding(len(words), 32), nn.Flatten(), nn.Linear(96, 32))
log_t = nn.Parameter(torch.tensor(2.0))
unit = lambda v: F.normalize(v, dim=-1)
opt = torch.optim.AdamW([*image_enc.parameters(), *text_enc.parameters(), log_t], lr=2e-3)

for step in range(600):
    # each caption once, with 4 images each: the same caption must never count as a negative of itself
    I = torch.stack([draw(*p) for p in seen for _ in range(4)]); T = torch.stack([encode(*p) for p in seen])
    logits = unit(image_enc(I)) @ unit(text_enc(T)).T * log_t.exp()                       # (images, captions)
    owner = torch.arange(len(seen)).repeat_interleave(4)
    image_to_text = F.cross_entropy(logits, owner)
    text_to_image = -logits.log_softmax(0)[torch.arange(len(I)), owner].mean()
    loss = (image_to_text + text_to_image) / 2
    opt.zero_grad(); loss.backward(); opt.step()

image_enc.eval()
with torch.inference_mode():
    class_vecs = unit(text_enc(torch.stack([encode(*p) for p in pairs])))                # all 12, including the new one
    def accuracy(group, n=60):
        hits = [((unit(image_enc(torch.stack([draw(*p) for _ in range(n)]))) @ class_vecs.T).argmax(1) == pairs.index(p)).float().mean() for p in group]
        return torch.stack(hits).mean().item()
    print(f"seen combinations: {accuracy(seen):.0%}")
    print(f"never seen {HELD_OUT}: {accuracy([HELD_OUT]):.0%}   (chance {1 / len(pairs):.0%})")
