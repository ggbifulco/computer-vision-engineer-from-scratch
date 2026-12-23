[Computer Vision Engineer from scratch](../../../README.md) / [Locating and following](../README.md)

# Object detection: what and where

IoU, target assignment, NMS and a detector that really learns.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 100 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/14-object-detection/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/object-detection)

## Why you need it

Classifying answers one question about the whole image. In the real world there are seven cars, two bikes and a dog, and you need to know where. The new difficulty is that the **number** of answers is not known in advance, while a network has a fixed-size output.

## How it works

Single-shot detectors solve it by dividing the image into a grid and having each cell say "is an object's centre here? at what distance from its edges? which class?".

Four ingredients:
- **IoU**: shared area over total area of two boxes. It measures how well they coincide.
- **Assignment**: which cell is responsible for which object in training. It is the choice that most separates modern models.
- **Loss**: one for presence, one for position. Almost all cells are background, so it needs balancing (focal loss).
- **NMS**: at the end you keep the most confident boxes and discard those overlapping them too much.

The DETR family takes another road: a fixed set of "queries" that a transformer matches to objects one to one, with no NMS.

## Build it

A minimal but complete detector, trained in about a minute on CPU to find one to three rectangles.

```python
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
```

Run it: `python learn.py run 14`. On a laptop CPU it prints (times will differ):

```text
found 323/330 objects, false alarms 1, mean IoU 0.84
```

## In production

In a real project start from a pre-trained model: the RT-DETR or D-FINE family, or YOLO. **Check the licence**: some very popular implementations are AGPL and need a commercial licence for closed products. Input resolution is the strongest lever for small objects, and for huge images it pays to analyse overlapping tiles and merge the results.

## Where it breaks

- **Mixed-up box formats.** `x1y1x2y2`, `xywh`, normalised centre: always draw annotations before training.
- **Unannotated objects.** The model is punished for finding them, and learns to ignore them.
- **No empty images in the dataset.** In production the model sees objects everywhere.

## Exercise: Boxes without confusion

Half of all detection bugs are format mix-ups. Write safe conversions, an NMS that never deletes a dog because it stands in front of a person, and GIoU, which still gives a useful signal when two boxes do not touch.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 14
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Annotate 150 images of an object of your choice and fine-tune a pre-trained detector. **Done when** it works on a video shot in a place not in the dataset and you have sorted 20 errors by cause.

## Check your understanding

**1. What is non-maximum suppression for?**

- **A.** To improve colours
- **B.** To remove duplicate detections of the same object
- **C.** To enlarge boxes

<details>
<summary>Answer</summary>

**B.** Neighbouring cells detect the same object: you keep the most confident.

</details>

**2. A crowd of people overlapping. With NMS you risk…**

- **A.** deleting real people
- **B.** seeing inverted colours
- **C.** nothing in particular

<details>
<summary>Answer</summary>

**A.** Two overlapping people look like a duplicate. Higher thresholds or NMS-free models help.

</details>

## Go deeper

- [You Only Look Once](https://arxiv.org/abs/1506.02640)
- [End-to-End Object Detection with Transformers (DETR)](https://arxiv.org/abs/2005.12872)
- [RT-DETR: DETRs Beat YOLOs on Real-time Object Detection](https://arxiv.org/abs/2304.08069)

---

[← 13. Building an image dataset](../13-vision-data/README.md) &nbsp;·&nbsp; [15. mAP without mystery →](../15-detection-metrics/README.md)
