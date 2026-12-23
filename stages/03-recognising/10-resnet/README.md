[Computer Vision Engineer from scratch](../../../README.md) / [Recognising](../README.md)

# ResNet: how to go deep

Residual blocks, batch norm and the skeleton of a modern CNN.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 80 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/10-resnet/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/resnet)

## Why you need it

Until 2015 adding layers beyond a point made networks worse, even on training data. The solution is one line: `output = x + f(x)`. Today that line is inside every ResNet, every transformer, every diffusion model.

## How it works

With a **residual connection** a block learns only the correction to apply. If nothing is needed, `f(x)` just goes to zero: easy. In the backward pass the gradient has a clear road to the first layers.

A CNN's **skeleton** always follows the same rhythm: a stem that lowers resolution, then four stages. At each stage the side halves and channels double: less "where", more "what". At the end a global average turns the map into a vector and a linear layer classifies.

**Batch norm** normalises each channel using the current batch in training and running averages in evaluation. Hence the importance of `model.eval()`.

## Build it

First we measure the gradient reaching the first layer, with and without residuals. Then a small complete ResNet on synthetic images.

```python
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0)

class Block(nn.Module):
    def __init__(self, cin, cout, stride=1, residual=True):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.n1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.n2 = nn.BatchNorm2d(cout)
        self.residual = residual
        # when the shape changes, a 1x1 conv adapts the shortcut
        self.short = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
    def forward(self, x):
        y = self.n2(self.c2(F.relu(self.n1(self.c1(x)))))
        return F.relu(y + self.short(x)) if self.residual else F.relu(y)

def shapes(n, size=24):
    """Class 0: horizontal bar, 1: vertical bar, 2: square. Random position, brightness and noise."""
    x, y = torch.randn(n, 1, size, size) * 0.4, torch.randint(0, 3, (n,))
    for i in range(n):
        h, w = [(3, 12), (12, 3), (7, 7)][y[i]]
        r, c = torch.randint(0, size - h, ()).item(), torch.randint(0, size - w, ()).item()
        x[i, 0, r:r + h, c:c + w] += 1 + torch.rand(())
    return x, y

for residual in (False, True):
    deep = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1), *[Block(16, 16, residual=residual) for _ in range(25)])
    deep(shapes(16)[0]).square().mean().backward()
    first, last = deep[1].c1.weight.grad.norm(), deep[-1].c1.weight.grad.norm()
    print(f"50 layers, residual={residual!s:5}: gradient first block / last block = {first / last:.1e}")

net = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
                    Block(16, 16), Block(16, 32, 2), Block(32, 64, 2),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 3))
X, y = shapes(1500); Xt, yt = shapes(500)
opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
for epoch in range(4):
    net.train()
    for i in torch.randperm(1500).split(64):
        loss = F.cross_entropy(net(X[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.inference_mode(): print(f"epoch {epoch}: test accuracy {(net(Xt).argmax(1) == yt).float().mean():.1%}")
```

In a healthy network the two gradients have the same order of magnitude. Without residuals, here, the first block's is over a hundred times larger: no learning rate suits every layer. In networks without batch norm the opposite often happens and the gradient vanishes. Either way the remedy is the direct path `x + f(x)`.

Run it: `python learn.py run 10`. On a laptop CPU it prints (times will differ):

```text
50 layers, residual=False: gradient first block / last block = 1.2e+02
50 layers, residual=True : gradient first block / last block = 2.0e+00
epoch 0: test accuracy 99.4%
epoch 1: test accuracy 100.0%
epoch 2: test accuracy 100.0%
epoch 3: test accuracy 100.0%
```

## In production

Do not write your own ResNet for a project: take a pre-trained backbone from `timm` or `torchvision`. ResNet-50 remains a great starting point, ConvNeXt a solid update, EfficientNet and MobileNet sensible on small devices. Compare **measured latency** on your hardware, not operation counts: they often disagree.

## Where it breaks

- **Forgotten `model.eval()`.** With batch norm an image's result depends on its neighbours in the batch.
- **Dropping resolution too soon.** Small objects vanish already in the stem.
- **Freezing weights but not batch norm.** Statistics keep changing and the "frozen" model drifts.

## Exercise: Fuse batch norm away

In inference batch norm is just a multiplication and an addition per channel, so it can be absorbed by the convolution before it. Same outputs, one layer less: every deployment tool does it. Then predict when a ResNet block needs a projection on its shortcut.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 10
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Train 20- and 56-layer networks on CIFAR-10, with and without residuals. **Done when** you reproduce the paper's plot: the deep plain network has higher *training* error.

## Check your understanding

**1. A 50-layer network without residuals does worse than a 20-layer one even on training data. Overfitting?**

- **A.** No: it is an optimisation problem
- **B.** Yes, it is too big
- **C.** Yes, it needs more data

<details>
<summary>Answer</summary>

**A.** If it were overfitting the training error would be lower, not higher.

</details>

**2. Batches of 2 images because of memory. What goes wrong?**

- **A.** The learning rate turns negative
- **B.** Batch norm statistics are too noisy
- **C.** Convolutions stop working

<details>
<summary>Answer</summary>

**B.** Mean and variance estimated from two examples. Use GroupNorm or freeze batch norm.

</details>

## Go deeper

- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)

---

[← 9. Convolutions and receptive field](../09-convolutions/README.md) &nbsp;·&nbsp; [11. Data augmentation that reflects reality →](../11-image-augmentation/README.md)
