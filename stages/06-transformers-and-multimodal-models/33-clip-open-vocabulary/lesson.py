"""CLIP: recognising what you can describe

A classifier knows only the classes of its training. You build a model that compares photos and sentences, recognises a combination it never saw and can also say "none of these".
https://futureintelligence.space/academy/paths/computer-vision-engineer/clip-open-vocabulary
"""
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

unit = lambda v: F.normalize(v, dim=-1)                          # length 1: only direction counts

photos = unit(torch.tensor([[0.9, 0.1, 0.2], [0.1, 1.0, 0.0], [0.2, 0.1, 0.8]]))
texts = unit(torch.tensor([[1.0, 0.0, 0.1], [0.0, 0.9, 0.2], [0.1, 0.0, 1.0]]))
table = photos @ texts.T                                         # each photo with each caption
print(table.numpy().round(2))
for heat in (1, 10):
    chance = (table * heat).softmax(1)[0]
    print(f"photo 1, scores x {heat:<2}: caption probabilities", chance.numpy().round(2))
print(f"loss {F.cross_entropy(table * 10, torch.arange(3)):.3f}")

COLOURS = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1), "yellow": (1, 1, 0)}
SHAPES = ["square", "circle", "cross"]
WORDS = {w: i for i, w in enumerate(["a", *COLOURS, *SHAPES])}
SIZE = 24
yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")

def draw(colour, shape):
    r = torch.randint(5, 8, ()).item()
    cy, cx = torch.randint(r, SIZE - r, (2,)).tolist()
    dy, dx = (yy - cy).abs(), (xx - cx).abs()
    where = {"square": (dy < r) & (dx < r), "circle": dy ** 2 + dx ** 2 < r * r,
             "cross": ((dy < 2) & (dx < r)) | ((dx < 2) & (dy < r))}[shape]
    ink = torch.tensor(COLOURS[colour]).float()[:, None, None]
    return torch.randn(3, SIZE, SIZE) * 0.15 + where * ink

def read(*words): return torch.tensor([WORDS[w] for w in ("a", *words)])

pairs = [(c, s) for c in COLOURS for s in SHAPES]
NEW = ("yellow", "cross")                                        # never shown in training
seen = [p for p in pairs if p != NEW]
print(f"{len(pairs)} combinations, {len(seen)} in training. A caption is {read(*NEW).tolist()}")

def layer(a, b): return nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.GroupNorm(8, b), nn.ReLU())

eye = nn.Sequential(layer(3, 32), layer(32, 64), layer(64, 64), nn.Flatten(), nn.Linear(576, 32))
reader = nn.Sequential(nn.Embedding(len(WORDS), 32), nn.Flatten(), nn.Linear(96, 32))
log_heat = nn.Parameter(torch.tensor(2.0))                       # learned as well
opt = torch.optim.AdamW([*eye.parameters(), *reader.parameters(), log_heat], lr=2e-3)

captions = torch.stack([read(*p) for p in seen])
owner = torch.arange(len(seen)).repeat_interleave(4)             # 4 photos for each caption
plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=1201)
for step in range(1201):
    x = torch.stack([draw(*seen[k]) for k in owner.tolist()])
    table = unit(eye(x)) @ unit(reader(captions)).T * log_heat.exp()
    photo_to_text = F.cross_entropy(table, owner)
    text_to_photo = -table.log_softmax(0)[torch.arange(len(x)), owner].mean()
    loss = (photo_to_text + text_to_photo) / 2
    opt.zero_grad(); loss.backward(); opt.step(); plan.step()
    if step % 400 == 0: print(f"step {step}: loss {loss.item():.3f}, heat {log_heat.exp():.1f}")

@torch.no_grad()
def look(*what, n=60): return unit(eye(torch.stack([draw(*what) for _ in range(n)])))

with torch.no_grad(): classes = unit(reader(torch.stack([read(*p) for p in pairs])))

def accuracy(p): return ((look(*p) @ classes.T).argmax(1) == pairs.index(p)).float().mean().item()

print(f"combinations seen in training: {sum(map(accuracy, seen)) / len(seen):.0%}")
print(f"'a {' '.join(NEW)}', never seen: {accuracy(NEW):.0%} (at random {1 / len(pairs):.0%})")

gallery = [pairs[k] for k in torch.randint(0, len(pairs), (200,)).tolist()]
with torch.no_grad(): album = unit(eye(torch.stack([draw(*p) for p in gallery])))

def search(*words, k=5):
    """The photos closest to a sentence"""
    with torch.no_grad(): score = album @ unit(reader(read(*words)[None]))[0]
    return [" ".join(gallery[i]) for i in score.topk(k).indices.tolist()]

print("search 'a blue circle':", search("blue", "circle"))

some = [p for p in pairs if p[0] in ("red", "green")]            # the classes the shop knows
vectors = classes[[pairs.index(p) for p in some]]
inside = torch.cat([(look(*p) @ vectors.T).amax(1) for p in some])
outside = torch.cat([(look(*p) @ vectors.T).amax(1) for p in pairs if p not in some])
print(f"best similarity: known things {inside.mean():.2f}, unknown things {outside.mean():.2f}")
for limit in (-1, 0.5, 0.8):
    print(f"threshold {limit:>4}: known kept {(inside > limit).float().mean():.0%},",
          f"unknown refused {(outside <= limit).float().mean():.0%}")
