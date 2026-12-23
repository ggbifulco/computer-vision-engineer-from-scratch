[Computer Vision Engineer from scratch](../../../README.md) / [Modern vision](../README.md)

# Vision Transformer

An image as a sequence of patches: what you gain and what you pay.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/19-vision-transformer/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-transformer)

## Why you need it

The same architecture that processes text works on images almost unchanged. That has unified the field: CLIP, SAM, DINO and multimodal models all have a ViT at their centre. Knowing it means you can read most of modern vision.

## How it works

The image is cut into square **patches**, say 16×16. Each is flattened and projected into a vector: a token. Position is added, tokens go through transformer blocks (this time **without a mask**: every patch sees all the others), and you classify from the mean of tokens or a dedicated one.

Compared with a CNN:
- **Pros**: every layer sees the whole image; it scales very well with data; it combines easily with text.
- **Cons**: no innate knowledge of locality; cost grows with the **square** of the tokens, so doubling the side costs 16 times more in attention.

Swin limits attention to local windows and recovers a staged structure, useful for detection and segmentation.

## Build it

A complete ViT on 8×8 digits, with a curious test: what happens if we drop positions and shuffle the patches?

```python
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
```

Without positions the model is a "bag of patches": shuffling changes nothing, because it never knew where they were.

Run it: `python learn.py run 19`. On a laptop CPU it prints (times will differ):

```text
tokens for an 8x8 image, patch 2: 16
positions=True   accuracy 91.4%   with shuffled patches 12.8%
positions=False  accuracy 71.8%   with shuffled patches 71.8%
224px -> 196 tokens, 0.04M attention entries per head
448px -> 784 tokens, 0.61M attention entries per head
896px -> 3136 tokens, 9.83M attention entries per head
```

## In production

Do not train a ViT from scratch on a small dataset: use pre-trained weights, preferably self-supervised. If you change resolution you must interpolate position embeddings, which `timm` does for you. On constrained devices always compare with a CNN: at equal accuracy it can be faster. Smaller patches (14 or 8) help with fine detail at considerable cost.

## Where it breaks

- **Details smaller than a patch.** A 4-pixel flaw in a 16-pixel patch is diluted from the first step.
- **Training without warm-up.** Transformers are sensitive to the initial learning rate.
- **Attention maps taken as explanations.** Some background tokens hoard meaningless attention: *registers* exist for this reason.

## Exercise: Patches out, patches back

Write the two operations every ViT relies on: cutting an image into patches and putting it back together. Then do what you need whenever the resolution changes: interpolate the position embeddings, leaving the class token alone.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 19
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Compare a pre-trained ViT-S and ResNet-50 on your dataset with 1%, 10% and 100% of the data. **Done when** you have both curves and the latency measured on the target machine.

## Check your understanding

**1. A 224×224 image with patch size 16. How many tokens?**

- **A.** 196
- **B.** 224
- **C.** 3136

<details>
<summary>Answer</summary>

**A.** 14 × 14 = 196, plus a class token if used.

</details>

**2. Why does a ViT from scratch on little data lose to a CNN?**

- **A.** It has fewer parameters
- **B.** It must learn from data that nearby pixels are related
- **C.** It ignores colour

<details>
<summary>Answer</summary>

**B.** A CNN has locality and weight sharing built into the architecture.

</details>

## Go deeper

- [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- [Swin Transformer](https://arxiv.org/abs/2103.14030)
- [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588)

---

[← 18. Attention, one tensor at a time](../18-attention/README.md) &nbsp;·&nbsp; [20. CLIP and open-vocabulary vision →](../20-clip-open-vocabulary/README.md)
