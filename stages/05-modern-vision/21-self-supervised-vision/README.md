[Computer Vision Engineer from scratch](../../../README.md) / [Modern vision](../README.md)

# Learning from images without labels

Contrast, distillation and reconstruction: SimCLR, DINO, MAE.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/21-self-supervised-vision/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/self-supervised-vision)

## Why you need it

Labels cost money, images do not: every factory, hospital or satellite makes millions. Self-supervised learning creates the task from the data itself. The resulting backbones often beat those trained with labels, especially far from the usual photos of dogs and mugs.

## How it works

Three ideas, three families:

- **Contrast** (SimCLR, MoCo): two altered versions of one image must have close vectors, different images distant ones. Augmentations define what to ignore.
- **Distillation** (DINO): a student imitates a teacher that is a moving average of itself. No negatives, some tricks to avoid collapse.
- **Reconstruction** (MAE): hide 75% of patches and ask for them back.

You evaluate by freezing the network and training a linear classifier on top (*linear probe*), or by looking at nearest neighbours.

## Build it

SimCLR on digits, never using labels. Then a linear classifier with only 5 examples per class, compared with raw pixels and a random network.

```python
import copy, numpy as np, torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
torch.manual_seed(0); rng = np.random.default_rng(0)

d = load_digits(); X = torch.tensor(d.images / 16, dtype=torch.float32)[:, None]; y = d.target

def view(x):
    """A random small rotation, scale and shift, plus noise: things that do not change the digit."""
    n = len(x); a = (torch.rand(n) - .5) * 0.7; s = 1 + (torch.rand(n) - .5) * 0.4
    theta = torch.stack([torch.stack([s * a.cos(), -s * a.sin(), (torch.rand(n) - .5) * .5], 1),
                         torch.stack([s * a.sin(), s * a.cos(), (torch.rand(n) - .5) * .5], 1)], 1)
    return F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False) + 0.1 * torch.randn_like(x)

conv = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())
encoder = nn.Sequential(conv(1, 32), conv(32, 64), nn.MaxPool2d(2), conv(64, 64), nn.AdaptiveAvgPool2d(2), nn.Flatten())
random_net = copy.deepcopy(encoder)
head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 32))      # used in training, then thrown away

def nt_xent(a, b, t=0.2):
    z = F.normalize(torch.cat([a, b]), dim=1); sim = z @ z.T / t
    sim.fill_diagonal_(-1e9)                                                  # you are not your own neighbour
    n = len(a); target = torch.cat([torch.arange(n) + n, torch.arange(n)])    # my partner is the other view
    return F.cross_entropy(sim, target)

opt = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=2e-3)
for epoch in range(30):
    for i in torch.randperm(len(X)).split(256):
        loss = nt_xent(head(encoder(view(X[i]))), head(encoder(view(X[i]))))
        opt.zero_grad(); loss.backward(); opt.step()

@torch.inference_mode()
def feats(net): f = net.eval()(X).numpy(); return (f - f.mean(0)) / (f.std(0) + 1e-6)

def probe(f, per_class=5, runs=20):
    acc = []
    for _ in range(runs):
        tr = np.concatenate([rng.choice(np.where(y == c)[0], per_class, replace=False) for c in range(10)])
        te = np.setdiff1d(np.arange(len(y)), tr)
        acc.append(LogisticRegression(max_iter=2000, C=0.1).fit(f[tr], y[tr]).score(f[te], y[te]))
    return np.mean(acc)

for name, f in {"raw pixels": X.flatten(1).numpy(), "random network": feats(random_net), "self-supervised": feats(encoder)}.items():
    print(f"{name:16s} linear probe, 5 labels per class: {probe(f):.1%}")
f = feats(encoder); f = f / np.linalg.norm(f, axis=1, keepdims=True)
s = f @ f.T; np.fill_diagonal(s, -1); print(f"nearest neighbour has the same digit: {(y[s.argmax(1)] == y).mean():.1%}")
```

Run it: `python learn.py run 21`. On a laptop CPU it prints (times will differ):

```text
raw pixels       linear probe, 5 labels per class: 83.7%
random network   linear probe, 5 labels per class: 86.1%
self-supervised  linear probe, 5 labels per class: 93.3%
nearest neighbour has the same digit: 98.6%
```

## In production

Pre-training from scratch is almost never worth it: start from DINOv2 or DINOv3 with public frozen weights. If your domain is very distant (microscopy, X-ray, thermal), continue pre-training on your unlabelled images. DINO's dense features are also excellent for correspondence, few-shot segmentation and anomaly search.

## Where it breaks

- **Augmentation that erases useful information.** If colour matters and you alter it, the network learns to ignore it.
- **Unlabelled data full of duplicates.** In contrastive learning they become false negatives: you push an image away from itself.
- **Trusting the loss.** It can fall while features worsen. Evaluate with a linear probe during training.

## Exercise: Masks, teachers and k-NN

Build three pieces used by MAE and DINO: a random mask that lets you put everything back in order, a teacher that follows the student slowly, and the k-NN evaluation that judges features with no training at all.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 21
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Take a specialist dataset and compare supervised, CLIP and DINO features with 1, 5 and 20 examples per class. **Done when** you have a chart with error bars and a reasoned recommendation.

## Check your understanding

**1. What is collapse in self-supervised learning?**

- **A.** The loss becomes infinite
- **B.** The network outputs the same vector for every image
- **C.** The dataset is corrupted

<details>
<summary>Answer</summary>

**B.** 'Make two views equal' has a trivial solution: make everything equal.

</details>

**2. You have 100,000 images, 500 labelled. Which plan?**

- **A.** Discard the unlabelled ones
- **B.** Label everything by hand
- **C.** Start from a self-supervised backbone, possibly adapted to your images

<details>
<summary>Answer</summary>

**C.** Unlabelled images still teach the structure of the domain.

</details>

## Go deeper

- [SimCLR](https://arxiv.org/abs/2002.05709)
- [Emerging Properties in Self-Supervised Vision Transformers (DINO)](https://arxiv.org/abs/2104.14294)
- [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377)

---

[← 20. CLIP and open-vocabulary vision](../20-clip-open-vocabulary/README.md) &nbsp;·&nbsp; [22. Diffusion: generating by removing noise →](../22-diffusion/README.md)
