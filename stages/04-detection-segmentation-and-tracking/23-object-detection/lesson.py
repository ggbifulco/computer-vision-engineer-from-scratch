"""Object detection: finding objects and saying where they are

Knowing there is a car in the photo is not enough: how many, and where? You build a detector from scratch that divides the photo into cells, proposes boxes and removes the duplicates.
https://futureintelligence.space/academy/paths/computer-vision-engineer/object-detection
"""
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

SIZE = 64
NAMES = ["box", "ball"]

def iou(a, b):
    """Boxes x1, y1, x2, y2: (n, 4) and (m, 4) -> (n, m) table of overlaps"""
    top_left = torch.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = (bottom_right - top_left).clamp(min=0).prod(-1)     # 0 if they do not touch
    area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return shared / (area(a)[:, None] + area(b)[None] - shared)

real = torch.tensor([[10., 10, 30, 30]])
guesses = torch.tensor([[10., 10, 30, 30], [15, 10, 35, 30], [20, 20, 40, 40], [40, 40, 60, 60]])
print("IoU:", [round(v, 2) for v in iou(real, guesses)[0].tolist()])

yy, xx = torch.meshgrid(torch.arange(SIZE) + 0.5, torch.arange(SIZE) + 0.5, indexing="ij")

def scene():
    """A noisy photo with one to four objects, their boxes and their classes"""
    img, boxes, classes = torch.randn(1, SIZE, SIZE) * 0.25, [], []
    for _ in range(torch.randint(1, 5, ()).item()):
        w = torch.randint(10, 25, ()).item()
        x, y = torch.randint(0, SIZE - w, (2,)).tolist()
        new = torch.tensor([[x, y, x + w, y + w]]).float()
        if boxes and iou(new, torch.cat(boxes)).max() > 0.1:     # not one on top of the other
            continue
        kind = torch.randint(0, 2, ()).item()
        inside = (xx > x) & (xx < x + w) & (yy > y) & (yy < y + w)
        if kind == 1:
            inside = (xx - x - w / 2) ** 2 + (yy - y - w / 2) ** 2 < (w / 2) ** 2
        img[0][inside] += 0.6 + 0.6 * torch.rand(())
        boxes.append(new); classes.append(kind)
    return img, torch.cat(boxes), torch.tensor(classes)

photos = [scene() for _ in range(2000)]
test = [scene() for _ in range(300)]
count = [len(b) for _, b, _ in photos]
print(f"{len(photos)} photos, from {min(count)} to {max(count)} objects each")

GRID, CELL = 8, SIZE // 8                                        # 8 x 8 cells of 8 pixels
centre = (torch.arange(GRID) + 0.5) * CELL
cy, cx = torch.meshgrid(centre, centre, indexing="ij")

def targets(boxes, classes):
    """What each cell should answer: the class (or nothing) and the distance of the four sides"""
    what, where = torch.zeros(2, GRID, GRID), torch.zeros(4, GRID, GRID)
    for (x1, y1, x2, y2), k in zip(boxes.tolist(), classes.tolist()):
        mx, my, reach = (x1 + x2) / 2, (y1 + y2) / 2, max((x2 - x1) / 3, CELL / 2)
        mine = ((cx - mx).abs() <= reach) & ((cy - my).abs() <= reach)   # cells near the middle
        what[:, mine] = 0
        what[k, mine] = 1
        where[:, mine] = torch.stack([cx - x1, cy - y1, x2 - cx, y2 - cy])[:, mine] / CELL
    return what, where

X = torch.stack([p[0] for p in photos])
pairs = [targets(b, c) for _, b, c in photos]
WHAT, WHERE = (torch.stack(v) for v in zip(*pairs))
print("answers for one photo:", tuple(WHAT[0].shape), "and", tuple(WHERE[0].shape))
print(f"cells with an object: {WHAT.amax(1).mean():.1%}, all the others are background")

def step(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

net = nn.Sequential(step(1, 16, 2), step(16, 32, 2), step(32, 64, 2),    # 64 -> 32 -> 16 -> 8
                    step(64, 64), step(64, 64), nn.Conv2d(64, 6, 1))
nn.init.constant_(net[-1].bias[:2], -3.0)                        # start from "nothing here"
print("a photo becomes", tuple(net(X[:1]).shape))

def loss(out, what, where):
    p, there = out[:, :2].sigmoid(), what.amax(1) > 0
    miss = F.binary_cross_entropy_with_logits(out[:, :2], what, reduction="none")
    sure = torch.where(what > 0, p, 1 - p)                       # how right it already is
    focal = ((1 - sure) ** 2 * miss).sum() / there.sum()
    sides = F.smooth_l1_loss(out[:, 2:].movedim(1, -1)[there], where.movedim(1, -1)[there])
    return focal + 2 * sides

opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
plan = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=15 * 63)
for epoch in range(15):
    for i in torch.randperm(len(X)).split(32):
        value = loss(net(X[i]), WHAT[i], WHERE[i])
        opt.zero_grad(); value.backward(); opt.step(); plan.step()
    if epoch % 7 == 0: print(f"epoch {epoch:>2}: loss {value.item():.3f}")

@torch.no_grad()
def raw(img):
    """All the boxes the grid proposes, with their confidence and class"""
    out = net.eval()(img[None])[0]
    score, kind = out[:2].sigmoid().max(0)
    left, up, right, down = out[2:] * CELL
    boxes = torch.stack([cx - left, cy - up, cx + right, cy + down], -1)
    return boxes.view(-1, 4), score.view(-1), kind.view(-1)

img, real, kinds = test[6]
boxes, score, kind = raw(img)
sure = score > 0.4
print(f"{len(real)} objects in the photo, {sure.sum()} boxes proposed")
for b, s, k in zip(boxes[sure], score[sure], kind[sure]):
    print(f"  {NAMES[k]:<5}{s:.2f}", b.round().int().tolist())

def nms(boxes, score, kind, limit=0.5):
    """Keep the most confident box, drop those of the same class that overlap it, repeat"""
    order, keep = score.argsort(descending=True), []
    while len(order):
        best, rest = order[0], order[1:]
        keep.append(best.item())
        same = (iou(boxes[best][None], boxes[rest])[0] > limit) & (kind[rest] == kind[best])
        order = rest[~same]
    return torch.tensor(keep, dtype=torch.long)

def detect(img, confidence=0.4):
    boxes, score, kind = raw(img)
    boxes, score, kind = (v[score > confidence] for v in (boxes, score, kind))
    k = nms(boxes, score, kind)
    return boxes[k], score[k], kind[k]

print("after NMS:", len(detect(img)[0]), "boxes")
print("real:     ", sorted(real.int().tolist()))
print("found:    ", sorted(detect(img)[0].round().int().tolist()))

def examine(confidence):
    found = total = false = 0
    for img, real, kinds in test:
        boxes, _, kind = detect(img, confidence)
        ok = (iou(real, boxes) > 0.5) & (kinds[:, None] == kind[None])
        total += len(real)
        found += ok.any(1).sum().item()                          # objects with a good box
        false += (~ok.any(0)).sum().item()                       # boxes with no object
    return found, total, false

for confidence in (0.05, 0.2, 0.4, 0.6, 0.8):
    found, total, false = examine(confidence)
    print(f"confidence {confidence:.2f}: found {found} of {total}, false alarms {false}")
