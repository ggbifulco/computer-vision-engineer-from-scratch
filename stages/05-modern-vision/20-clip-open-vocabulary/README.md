[Computer Vision Engineer from scratch](../../../README.md) / [Modern vision](../README.md)

# CLIP and open-vocabulary vision

Images and text in one space: classifying without examples.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/20-clip-open-vocabulary/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/clip-open-vocabulary)

## Why you need it

A traditional classifier knows only the classes chosen before training. Adding one means collecting data and starting over. With open-vocabulary models the class is a sentence: "a yellow helmet on a shelf" works from minute one.

## How it works

CLIP has two encoders, one for images and one for text, trained together on hundreds of millions of pairs. In a batch of *N* pairs you compute the *N × N* similarity matrix: the **diagonal** must be high, everything else low. It is **contrastive** learning: each image has the other images' captions as negatives.

The result is a shared space that enables far more than classification:
- image **search** in words;
- dataset **filtering** and cleaning;
- **open detectors** (Grounding DINO, OWL) and text-guided **segmenters**.

A learnt **temperature** controls how strict the comparison is.

## Build it

A miniature CLIP on coloured shapes. The decisive test: does it recognise a combination it has **never seen** in training?

```python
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
```

Run it: `python learn.py run 20`. On a laptop CPU it prints (times will differ):

```text
seen combinations: 77%
never seen ('yellow', 'cross'): 97%   (chance 8%)
```

## In production

Start with SigLIP 2 or OpenCLIP. Wording matters: try several sentences per class ("a photo of…", "a close-up of…") and average the vectors. If you have labels, a linear classifier on CLIP features nearly always beats comparing with text. A very effective workflow: an open model to pre-annotate, human review, then a small fast model trained on that data.

## Where it breaks

- **Treating similarity as probability.** It always picks one of the classes you give: add a "none of these" option and a calibrated threshold.
- **Text inside the image.** An apple with an "iPod" label may become an iPod.
- **Web biases.** Check results by group before using it on people, or avoid that use altogether.

## Exercise: Zero-shot that can say "none of these"

A zero-shot classifier always picks one of your classes, even for a photo of something else. Average several prompts per class, add a rejection threshold, and measure text-to-image search properly.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 20
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Build a text search engine over your own photos. **Done when** for 20 queries written before seeing results the right photo is in the top five in at least 15, and you have noted which kinds of query fail.

## Check your understanding

**1. How does CLIP classify without training on your classes?**

- **A.** It compares the image with texts describing the classes
- **B.** It uses ImageNet classes
- **C.** It generates a caption

<details>
<summary>Answer</summary>

**A.** The closest text in the shared space wins: classes are words.

</details>

**2. On which task is CLIP notoriously weak?**

- **A.** Telling dogs from cats
- **B.** Counting objects and spatial relations
- **C.** Recognising scenes

<details>
<summary>Answer</summary>

**B.** Web captions rarely demand it: recognising the elements is enough.

</details>

## Go deeper

- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- [Sigmoid Loss for Language Image Pre-Training (SigLIP)](https://arxiv.org/abs/2303.15343)
- [Grounding DINO](https://arxiv.org/abs/2303.05499)

---

[← 19. Vision Transformer](../19-vision-transformer/README.md) &nbsp;·&nbsp; [21. Learning from images without labels →](../21-self-supervised-vision/README.md)
