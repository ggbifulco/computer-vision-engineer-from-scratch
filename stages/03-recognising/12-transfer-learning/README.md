[Computer Vision Engineer from scratch](../../../README.md) / [Recognising](../README.md)

# Transfer learning with little data

Reusing learnt features: freezing, unfreezing, choosing learning rates.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/12-transfer-learning/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/transfer-learning)

## Why you need it

Edges, textures, eyes, wheels: features useful for recognising a dog breed also help find a flaw in a weld. Starting from a model that has already seen millions of images turns a 100,000-example problem into one of a few hundred.

## How it works

Three levels of intervention, cheapest first:

1. **Fixed features**: the backbone does not change. Extract vectors once and train a linear classifier.
2. **Partial fine-tuning**: unlock the last stages, the most domain-specific.
3. **Full fine-tuning**: everything moves, with a learning rate 10 to 100 times lower for the backbone.

The choice depends on **how much data** you have and **how different** it is from the original. Little and similar: level 1. Plenty and different, such as X-rays or satellite images: level 3. The safe sequence is to train the head first, then unlock.

## Build it

To run without downloads we pre-train a network ourselves on seven noisy shapes and transfer it to three new ones, with only ten examples per class.

```python
import copy, numpy as np, torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0)

S = 24; yy, xx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")
def draw(kind):
    r = torch.randint(5, 8, ()).item(); cy, cx = torch.randint(r, S - r, (2,)).tolist()
    dy, dx = yy - cy, xx - cx; box = (dy.abs() < r) & (dx.abs() < r); disc = dy ** 2 + dx ** 2 < r * r
    m = [box, disc, box & (dy.abs() < 2), box & (dx.abs() < 2), box & ((dy - dx).abs() < 2),      # square, disc, bars, diagonal
         disc & (dy ** 2 + dx ** 2 > (r - 2) ** 2),                                              # ring
         box & (dy > 0), box & ((dy.abs() < 2) | (dx.abs() < 2)),                                 # half, plus
         box & (((dy - dx).abs() < 2) | ((dy + dx).abs() < 2)), box & (dy > dx)][kind]            # X, triangle
    return torch.randn(1, S, S) * 0.5 + m * (0.8 + 0.4 * torch.rand(()))
def dataset(kinds, n): return torch.stack([draw(k) for k in kinds for _ in range(n)]), torch.arange(len(kinds)).repeat_interleave(n)

conv = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())
def backbone(): return nn.Sequential(conv(1, 32), nn.MaxPool2d(2), conv(32, 64), nn.MaxPool2d(2), conv(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())

def train(model, X, y, groups, steps, freeze=None):
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    for _ in range(steps):
        model.train()
        if freeze is not None: freeze.eval()                # frozen also means frozen batch-norm statistics
        i = torch.randint(0, len(X), (min(64, len(X)),))
        loss = F.cross_entropy(model(X[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()

source = nn.Sequential(backbone(), nn.Linear(128, 7))
train(source, *dataset(range(7), 400), [{"params": source.parameters(), "lr": 3e-3}], 600)

NEW = (7, 8, 9)                                              # plus, X and triangle: never seen by the backbone
Xte, yte = dataset(NEW, 200)
def experiment(mode, seed, per_class=10):
    torch.manual_seed(seed); Xtr, ytr = dataset(NEW, per_class)
    b = backbone() if mode == "from scratch" else copy.deepcopy(source[0])
    m = nn.Sequential(b, nn.Linear(128, 3)); head = {"params": m[1].parameters(), "lr": 3e-3}
    if mode == "frozen features":
        for p in b.parameters(): p.requires_grad = False
        train(m, Xtr, ytr, [head], 200, freeze=b)
    else:
        lr_b = 3e-3 if mode == "from scratch" else 3e-4      # fine-tuning: gentle on the backbone
        train(m, Xtr, ytr, [{"params": b.parameters(), "lr": lr_b}, head], 200)
    m.eval()
    with torch.inference_mode(): return (m(Xte).argmax(1) == yte).float().mean().item()

for mode in ("from scratch", "frozen features", "fine-tuned"):
    acc = [experiment(mode, s) for s in range(5)]
    print(f"{mode:16s} {np.mean(acc):.1%} (worst of 5 runs {min(acc):.1%})")
```

Run it: `python learn.py run 12`. On a laptop CPU it prints (times will differ):

```text
from scratch     65.7% (worst of 5 runs 60.8%)
frozen features  83.4% (worst of 5 runs 78.8%)
fine-tuned       85.8% (worst of 5 runs 83.8%)
```

## In production

With `timm` two lines suffice: `create_model(name, pretrained=True, num_classes=0)` returns features. With little data try self-supervised backbones such as DINOv2 or DINOv3: with a linear classifier they often do very well without fine-tuning. Use the normalisation and resolution the model expects and check the weights' licence, which may rule out commercial use.

## Where it breaks

- **Shortcuts.** If all faulty parts were photographed in the evening, the model learns the light. Check with controlled images.
- **A test set that is too small.** With 20 images, each is worth 5 points. Repeat with different splits.
- **Images already seen in pre-training.** Famous public datasets give optimistic results.

## Exercise: Different speeds for different layers

Early layers know about edges and should barely move; the head knows nothing and should run. Build the optimiser groups that say so, without weight decay on biases and norms, and freeze properly: batch-norm statistics included.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 12
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

With your phone collect 30 photos for each of three categories of your own. **Done when** you compare fixed features and fine-tuning over five splits and have tried to fool the model by changing the background.

## Check your understanding

**1. You have 200 labelled images. First move?**

- **A.** A network from scratch
- **B.** A linear classifier on pre-trained features
- **C.** Collect a million images

<details>
<summary>Answer</summary>

**B.** It trains in seconds and immediately gives an honest baseline.

</details>

**2. Why give the backbone a lower learning rate than the head?**

- **A.** Because its weights are already good and only need touching up
- **B.** Because it is larger
- **C.** To save memory

<details>
<summary>Answer</summary>

**A.** Early on the random head yields large gradients that would wreck the features.

</details>

## Go deeper

- [timm: PyTorch Image Models](https://huggingface.co/docs/timm)
- [CS231n: Transfer Learning](https://cs231n.github.io/transfer-learning/)
- [DINOv2](https://arxiv.org/abs/2304.07193)

---

[← 11. Data augmentation that reflects reality](../11-image-augmentation/README.md) &nbsp;·&nbsp; [13. Building an image dataset →](../../04-locating-and-following/13-vision-data/README.md)
