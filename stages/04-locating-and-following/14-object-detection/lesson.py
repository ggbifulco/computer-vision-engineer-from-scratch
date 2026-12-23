"""Object detection: what and where

IoU, target assignment, NMS and a detector that really learns.
https://futureintelligence.space/academy/paths/computer-vision-engineer/object-detection
"""
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0)
S, G = 64, 8                                              # image side, cells per side
cell = S // G

def iou(a, b):                                            # (n, 4), (m, 4) -> (n, m)
    tl = torch.maximum(a[:, None, :2], b[None, :, :2]); br = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (br - tl).clamp(min=0).prod(-1)
    area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter)

def nms(boxes, scores, thr=0.4):
    order, keep = scores.argsort(descending=True), []
    while len(order):
        i = order[0]; keep.append(i.item())
        order = order[1:][iou(boxes[i][None], boxes[order[1:]])[0] < thr]
    return keep

def sample():
    img, boxes = torch.randn(1, S, S) * 0.2, []
    for _ in range(torch.randint(1, 4, ()).item()):
        w, h = torch.randint(10, 25, (2,)).tolist()
        x, y = torch.randint(0, S - w, ()).item(), torch.randint(0, S - h, ()).item()
        new = torch.tensor([[x, y, x + w, y + h]]).float()
        if boxes and iou(new, torch.cat(boxes)).max() > 0: continue          # keep objects apart
        img[0, y:y + h, x:x + w] += 1; boxes.append(new)
    return img, torch.cat(boxes)

centres = (torch.arange(G) + 0.5) * cell
cy, cx = torch.meshgrid(centres, centres, indexing="ij")

def targets(boxes):                                       # the cell holding the centre is responsible
    obj, reg = torch.zeros(G, G), torch.zeros(4, G, G)
    for x1, y1, x2, y2 in boxes.tolist():
        i, j = int((y1 + y2) / 2 // cell), int((x1 + x2) / 2 // cell)
        obj[i, j] = 1
        reg[:, i, j] = torch.stack([cx[i, j] - x1, cy[i, j] - y1, x2 - cx[i, j], y2 - cy[i, j]]) / cell
    return obj, reg

conv = lambda a, b, s: nn.Sequential(nn.Conv2d(a, b, 3, s, 1), nn.BatchNorm2d(b), nn.ReLU())
net = nn.Sequential(conv(1, 16, 2), conv(16, 32, 2), conv(32, 64, 2), conv(64, 64, 1), conv(64, 64, 1), nn.Conv2d(64, 5, 1))
nn.init.constant_(net[-1].bias[:1], -3.0)                 # start by assuming "background"

data = [sample() for _ in range(1500)]
X = torch.stack([d[0] for d in data]); T = [targets(d[1]) for d in data]
O, R = torch.stack([t[0] for t in T]), torch.stack([t[1] for t in T])
opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
for epoch in range(12):
    for i in torch.randperm(len(X)).split(32):
        out = net(X[i]); p, pos = out[:, 0], O[i] > 0
        bce = F.binary_cross_entropy_with_logits(p, O[i], reduction="none")
        focal = (torch.where(pos, 1 - p.sigmoid(), p.sigmoid()) ** 2 * bce).sum() / pos.sum()
        box = F.smooth_l1_loss(out[:, 1:].permute(0, 2, 3, 1)[pos], R[i].permute(0, 2, 3, 1)[pos])
        opt.zero_grad(); (focal + box).backward(); opt.step()

@torch.inference_mode()
def detect(img, conf=0.4):
    out = net.eval()(img[None])[0]; s = out[0].sigmoid(); r = out[1:] * cell
    boxes = torch.stack([cx - r[0], cy - r[1], cx + r[2], cy + r[3]], -1)[s > conf]
    k = nms(boxes, s[s > conf]); return boxes[k], s[s > conf][k]

found = total = false = 0; quality = []
for img, gt in [sample() for _ in range(200)]:
    b, _ = detect(img); total += len(gt)
    best = iou(gt, b).max(1).values if len(b) else torch.zeros(len(gt))
    found += (best > 0.5).sum().item(); quality += best[best > 0.5].tolist()
    false += (iou(b, gt).max(1).values <= 0.5).sum().item() if len(b) else 0
print(f"found {found}/{total} objects, false alarms {false}, mean IoU {sum(quality) / len(quality):.2f}")
