[Computer Vision Engineer from scratch](../../../README.md) / [Locating and following](../README.md)

# Segmentation with U-Net

A label for every pixel: encoder, decoder, skip connections and Dice.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 90 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/16-segmentation/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/segmentation)

## Why you need it

A box around a crack does not say how long it is. To measure areas, follow outlines or separate an object from its background you need a decision for every pixel. It is the typical task in medicine, quality control, agriculture and satellite mapping.

## How it works

There is a tension: to understand **what** is there you must look far, hence lower the resolution; to say **where** you need full resolution. **U-Net** solves it with a U shape: the encoder goes down and understands, the decoder comes back up, and **skip connections** carry fine details straight across.

Three kinds of segmentation: **semantic** (class per pixel), **instance** (separate objects), **panoptic** (both).

For the loss you usually combine cross-entropy and **Dice**: `2·|A∩B| / (|A| + |B|)`. The former is stable, the latter looks at overlap and ignores how much background there is.

## Build it

A compact U-Net that finds thin cracks in a noisy image, with and without skip connections.

```python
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
```

Run it: `python learn.py run 16`. On a laptop CPU it prints (times will differ):

```text
cracks cover 4.2% of the pixels: predicting 'nothing' scores 95.8% accuracy and Dice 0
skip=False  Dice 0.832  IoU 0.712
skip=True   Dice 0.975  IoU 0.951
```

## In production

Annotating masks costs ten times more than boxes. A model such as SAM, guided by clicks or boxes, prepares a draft and a person corrects it. In medicine `nnU-Net` is a tough reference to beat. On large images work in overlapping tiles and average the shared areas. Also score the quantity you actually care about: error on area, length, count.

## Where it breaks

- **Resizing masks with bilinear interpolation.** Classes that do not exist appear. Use nearest neighbour.
- **Edges annotated differently** by different people. The best achievable IoU may be 0.85.
- **Checkerboard artefacts** with transposed convolutions. Interpolate, then convolve.

## Exercise: Segment images larger than memory

A satellite image does not fit on the GPU. Cut it into overlapping tiles, predict each one, and blend them so no seam is visible. Then score the masks with a Dice that behaves on empty images.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 16
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

On a public dataset of cracks or cells train a U-Net with a pre-trained encoder. **Done when** beyond Dice you report the percentage error on length or count, on images from a different source.

## Check your understanding

**1. A lesion covers 0.5% of the image. With cross-entropy alone the model tends to…**

- **A.** always find it
- **B.** predict all background
- **C.** never converge

<details>
<summary>Answer</summary>

**B.** It is right on 99.5% of pixels. Dice measures overlap and is not fooled.

</details>

**2. You must count touching cells. Which kind of segmentation?**

- **A.** Semantic
- **B.** None
- **C.** Instance

<details>
<summary>Answer</summary>

**C.** Semantic says 'cell' for each pixel, without telling one from another.

</details>

## Go deeper

- [U-Net](https://arxiv.org/abs/1505.04597)
- [Segment Anything](https://arxiv.org/abs/2304.02643)

---

[← 15. mAP without mystery](../15-detection-metrics/README.md) &nbsp;·&nbsp; [17. Tracking: the same car, frame after frame →](../17-tracking/README.md)
