[Computer Vision Engineer from scratch](../../../README.md) / [Transformers and multimodal models](../README.md)

# Learning from photos without labels

Photos are plentiful, labels are not. You train a network without ever telling it what it is looking at, and with 5 labels per class you reach 94%. Then you see the ideas behind DINO and MAE.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/38-self-supervised-vision/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/self-supervised-vision)

## Why you need it

A factory has a camera that has taken a photo per second for two years: 60 million images. The labelled ones are 300. The classifier sees the 300 and ignores all the rest.

It is a waste. A child does not need someone to say "chair" ten thousand times. First they look at the world for months, understand that objects stay the same even if you change point of view, and when the word arrives a couple of examples are enough.

**Self-supervised learning** does the same. It invents an exercise whose solution is already in the data, and to solve it the network is forced to understand images. The labels come afterwards, and few are needed.

It is not a laboratory curiosity: models such as **DINO** are born this way, and their vectors often work better than those trained with labels, especially on photos far from those of the web.

In this lesson you train a network on handwritten digits without ever telling it which they are. Then you give it **a single label** per digit: it recognises 76% of them, against 65% for those starting from pixels.

## How it works

### First idea: recognising the twin

Take a photo and modify it twice at random: turn it a little, move it, add noise. You get two **views**. You know they come from the same photo, and you did not have to ask anyone.

![Turned, moved, dirtied: it is still the same digit](figures/views.en.svg)

*None of these views is identical to the original, but a person recognises the digit.*

The exercise for the network is: among all these photos, find the twin. To manage it, it must give nearby vectors to the two views, and distant ones to the other photos.

![The task: bring twins together, push the others apart](figures/pull.en.svg)

*It is the same contrastive learning as CLIP. There the pair was photo and sentence, here it is two views.*

The best-known method is called **SimCLR**. The loss is a cross-entropy: "among the 511 candidates, which is my twin?".

What does it learn? Everything that stays the same between the two views (the shape of the digit) and nothing of what changes (position, tilt, noise). So **you are the one deciding what matters**, by choosing the transformations. It is the most important point of the lesson.

### Collapse

There is a dangerous shortcut. If the network gave all photos the **same vector**, twins would be extremely close. Exercise solved without understanding anything: it is called **collapse**. In the contrastive method the other photos prevent it, because they must stay far away.

### Second idea: student and teacher

But the other photos cost, because many are needed together. And if two are very similar, pushing them apart is wrong. **DINO** does without them, with two copies of the same network.

![The student learns, the teacher follows it slowly](figures/teacher.en.svg)

*Only the student is trained.*

The **student** looks at one view, the **teacher** at another, and the student must give the same answer. The teacher is not trained: at each step its weights move very slightly towards those of the student.

$$\text{teacher} \leftarrow 0.996 \times \text{teacher} + 0.004 \times \text{student}$$

It is a slow average, so more stable. To avoid collapse small precautions are added to the teacher's answers, which stop a single answer from prevailing over the others.

Often the student is given a small crop and the teacher almost the whole photo. The student must guess the whole from a part: it sees an ear and must answer like someone who sees the dog.

### Third idea: filling the holes

**MAE** (*masked autoencoder*) covers 75% of the patches and asks the network to rebuild them. It is what language models do, when they guess the hidden words.

Why cover so many? If you hide a few it is enough to copy from nearby pixels. With three quarters covered you have to understand what is in the photo.

### How a mark is given

The loss does not say whether the features are useful for anything. You freeze the encoder and use one of these exams:

- **linear probe**: a linear classifier trained with the labels;
- **k-NN**: you look at whether the nearest photos belong to the same class.

## Build it

### Step 1: two views

`view` turns, resizes, moves and dirties each photo in a different way. The labels `y` exist, but we will use them only for the final exam.

```python
import copy
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)
rng = np.random.default_rng(0)

digits = load_digits()
X = torch.tensor(digits.images / 16).float()[:, None]
y = digits.target                                                # only for the final exam

def view(x):
    """The same photos, turned, resized, moved and dirtied a little: the digit is still that one"""
    n = len(x)
    angle, scale = (torch.rand(n) - 0.5) * 0.7, 1 + (torch.rand(n) - 0.5) * 0.4
    dx, dy = ((torch.rand(2, n) - 0.5) * 0.5)
    rows = [torch.stack([scale * angle.cos(), -scale * angle.sin(), dx], 1),
            torch.stack([scale * angle.sin(), scale * angle.cos(), dy], 1)]
    grid = F.affine_grid(torch.stack(rows, 1), x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False) + 0.1 * torch.randn_like(x)

two = view(X[:1]), view(X[:1])
print("two views of the same photo:", tuple(two[0].shape),
      f"| average difference {(two[0] - two[1]).abs().mean():.2f}")
```
```text
two views of the same photo: (1, 1, 8, 8) | average difference 0.16
```

### Step 2: the loss

We put the two series of views in a single list and compare each vector with all the others. If photo 0 is in row 0, its twin is in row $n$.

```python
def contrast(a, b, heat=5.0):
    """Each view must recognise its twin among all the others"""
    z = F.normalize(torch.cat([a, b]), dim=1)                    # 2n vectors of length 1
    table = z @ z.T * heat
    table.fill_diagonal_(-1e9)                                # comparing with yourself is cheating
    n = len(a)
    twin = torch.cat([torch.arange(n) + n, torch.arange(n)])     # where my other view is
    return F.cross_entropy(table, twin)

v = torch.eye(4)                                                 # 4 photos, 4 different vectors
print(f"twins equal, others different: loss {contrast(v, v):.2f}")
print(f"everything equal:              loss {contrast(v * 0 + 1, v * 0 + 1):.2f}")
print(f"twins mixed up:                loss {contrast(v, v.roll(1, 0)):.2f}")
```
```text
twins equal, others different: loss 0.04
everything equal:              loss 1.95
twins mixed up:                loss 5.04
```

Look at the middle row. When all the vectors are equal the loss is 1.95, much higher than 0.04: collapse does not pay.

### Step 3: training

The encoder is a small CNN. The **head** is needed only during training and is then thrown away: it is an experience repeated in many papers that the vectors **before** the head work better, because the head has already discarded information you might need.

```python
def layer(a, b): return [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU()]

encoder = nn.Sequential(*layer(1, 32), *layer(32, 64), nn.MaxPool2d(2), *layer(64, 64),
                        nn.AdaptiveAvgPool2d(2), nn.Flatten())   # 256 numbers per photo
untrained = copy.deepcopy(encoder)
head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 32))

opt = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=2e-3)
for epoch in range(31):
    total = 0
    for i in torch.randperm(1792).split(256):
        loss = contrast(head(encoder(view(X[i]))), head(encoder(view(X[i]))))
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item() / 7
    if epoch % 10 == 0: print(f"epoch {epoch:>2}: loss {total:.2f}")
```
```text
epoch  0: loss 5.30
epoch 10: loss 3.52
epoch 20: loss 3.33
epoch 30: loss 3.23
```

`y` does not appear anywhere in this code.

### Step 4: the exam

A linear classifier with 1, 5 or 20 labels per digit. We put it on top of three different descriptions of the same photo. The **untrained** network is a control: it tells us how much credit goes to the architecture and how much to training.

```python
@torch.no_grad()
def describe(net):
    f = net.eval()(X).numpy()
    return (f - f.mean(0)) / (f.std(0) + 1e-6)

def exam(f, labels, tries=20):
    """A linear classifier that sees only a few labels per digit"""
    got = []
    for _ in range(tries):
        a = [rng.choice(np.where(y == d)[0], labels, replace=False) for d in range(10)]
        a = np.concatenate(a)
        b = np.setdiff1d(np.arange(len(y)), a)
        model = LogisticRegression(max_iter=2000, C=0.1).fit(f[a], y[a])
        got.append(model.score(f[b], y[b]))
    return np.mean(got)

ways = {"pixels as they are": X.flatten(1).numpy(), "untrained network": describe(untrained),
        "self-supervised": describe(encoder)}
result = {name: [exam(f, n) for n in (1, 5, 20)] for name, f in ways.items()}
print(f"{'labels per digit':<20}{1:>7}{5:>7}{20:>7}")
for name, row in result.items(): print(f"{name:<20}" + "".join(f"{v:>7.1%}" for v in row))
```
```text
labels per digit          1      5     20
pixels as they are    65.0%  83.1%  90.5%
untrained network     59.6%  84.7%  93.6%
self-supervised       75.9%  93.7%  97.7%
```

![The same few labels, three ways of describing the photo](figures/exam.en.svg)

*The fewer labels you have, the more it matters to have looked at the photos first.*

With 5 labels per digit, 50 in all, you reach 94%. For pixels 200 are not enough.

### Step 5: finding similar photos

We modify each photo and ask which original resembles it most.

```python
torch.manual_seed(5)
turned = view(X)                                              # the same digits, photographed badly

@torch.no_grad()
def nearest(net):
    """For each badly taken photo, the most similar among the original ones (not itself)"""
    a = F.normalize(net(turned).flatten(1), dim=1)
    b = F.normalize(net(X).flatten(1), dim=1)
    return (a @ b.T).fill_diagonal_(-1).argmax(1).numpy()

for name, net in (("pixels as they are", nn.Identity()), ("untrained network", untrained),
                  ("self-supervised", encoder)):
    print(f"{name:<20} the most similar is the same digit: {(y[nearest(net)] == y).mean():.1%}")
```
```text
pixels as they are   the most similar is the same digit: 63.4%
untrained network    the most similar is the same digit: 60.1%
self-supervised      the most similar is the same digit: 91.2%
```

![Pixels compare positions, the network compares shapes](figures/neighbours.en.svg)

*Five cases in which the pixels are wrong and the network is not.*

From 63% to 91%, without a label. With this you build image search, duplicate cleaning and automatic grouping.

### Step 6: completing the photos

Now the third idea. The network receives the photo with holes and the map of the holes, and must guess the missing pixels. The loss looks **only at the hidden parts**.

```python
def hide(x, share=0.75, p=2):
    """Cover a share of the 2 x 2 patches with zeros, as MAE does"""
    b, _, h, w = x.shape
    n = (h // p) * (w // p)
    order = torch.rand(b, n).argsort(1)
    seen = (order < round(n * (1 - share))).float().view(b, 1, h // p, w // p)
    seen = F.interpolate(seen, scale_factor=p)                   # from patches to pixels
    return x * seen, seen

torch.manual_seed(0)
painter = nn.Sequential(*layer(2, 64), *layer(64, 64), *layer(64, 64), *layer(64, 64),
                        nn.Conv2d(64, 1, 1))
opt = torch.optim.AdamW(painter.parameters(), lr=3e-3)
for epoch in range(30):
    for i in torch.randperm(1500).split(128):
        part, seen = hide(X[i])
        miss = (painter(torch.cat([part, seen], 1)) - X[i]) ** 2 * (1 - seen)
        opt.zero_grad(); (miss.sum() / (1 - seen).sum()).backward(); opt.step()

part, seen = hide(X[1500:])
with torch.no_grad(): full = painter.eval()(torch.cat([part, seen], 1))
error = lambda guess: (((guess - X[1500:]) ** 2 * (1 - seen)).sum() / (1 - seen).sum()).item()
print(f"error on the hidden pixels: always grey {error(X[:1500].mean()):.3f},",
      f"average digit {error(X[:1500].mean(0)):.3f}, network {error(full):.3f}")
```
```text
error on the hidden pixels: always grey 0.145, average digit 0.073, network 0.057
```

![Three quarters hidden, and the network fills them in](figures/mae.en.svg)

*In the first column it imagines something that looks like a 7, but it was a 3. With so few pixels, you would be wrong too.*

It does better than the average digit, so it has understood something about shape. The drawing is not the goal: here too, when the work is done, you keep the part that reads the photo and throw away the one that draws.

Run it: `python learn.py run 38`.

## In production

### Use what already exists

Training a model like this from scratch takes millions of photos and many GPUs. Someone has already done it for you.

| Model | Method | Good for |
|---|---|---|
| **DINOv2** | Student and teacher | General starting point, Apache 2.0 licence |
| **DINOv3** | Student and teacher, on more data | Very precise vectors for each patch. It has its own licence, to be read |
| **MAE** | Reconstruction | Base for a full fine-tuning |
| **CLIP, SigLIP** | Photos and text | When you need language too |

```python
import torch
from transformers import AutoImageProcessor, AutoModel

name = "facebook/dinov2-small"
prepare, net = AutoImageProcessor.from_pretrained(name), AutoModel.from_pretrained(name).eval()
with torch.inference_mode():
    out = net(**prepare(images=photos, return_tensors="pt")).last_hidden_state
whole, pieces = out[:, 0], out[:, 1:]        # one vector per photo, one per patch
```

### The vectors of the patches

It is the most useful part of DINO, and the least exploited. Each patch has its own vector, and patches that show **the same thing** have nearby vectors, even in different photos. With this, without training, you can:

- **find defects**: save the vectors of a few dozen good parts. A patch far from all the saved ones is suspicious. It is the idea of methods such as PatchCore, widely used in quality control, where photos of defects are very few;
- **segment from one example**: you mark an object in a photo and look for similar patches in the others;
- **find corresponding points** between two photos of the same object.

### A case, from start to finish

A company makes bottle caps and wants to discard the damaged ones. It has thousands of photos of good caps and only 12 of faulty ones. With 12 examples you cannot train a classifier. With DINO's vectors you can start at once:

1. **Collect 100 photos of good caps**, taken on different days and shifts, and compute the vectors of their patches. This archive describes "what a normal cap is like".
2. **For each new cap** compute the vectors and, for each patch, the distance from the nearest one in the archive.
3. **The mark of the cap** is the largest distance among its patches. A scratch produces an area that looks like nothing seen before.
4. **Choose the threshold** on another 200 good photos, deciding how many needless rejects you can accept, and check that the 12 faulty ones exceed it.
5. **Show where**: the distances, put back on the grid, form a map that points at the suspicious spot. Those who work on the line trust a red blob on the defect far more than a number.

No training and no mask drawn by hand. The limit is that it finds **any** novelty, even a different shadow: the light must be kept constant, and the archive updated when something normal changes.

### When to continue training

If your images look like nothing found on the web (X-rays, infrared, microscope), the ready-made vectors may not be enough. Then you **start again from the existing weights** and continue the self-supervised training on your own unlabelled photos. But first do the linear probe with the weights as they are: often that is enough, and you have saved weeks.

### Choosing the transformations

Ask yourself just one question: *if I change this, does the answer I am looking for change?*

| Problem | Do not modify |
|---|---|
| Ripeness of fruit | Colour |
| Letters and digits | Mirroring, wide rotations |
| Very small scratches | Blur, crops that are too tight |
| Satellite photos | Almost nothing: you can even rotate by 180 degrees |

## Where it breaks

- **Transformations that erase the answer.** It is mistake number one. The network learns to ignore exactly what you need, and no loss will tell you.
- **Trusting the loss.** It can fall while the features get worse. Now and then, during training, do a linear probe.
- **Archives full of duplicates.** Two almost identical frames are treated as different photos and pushed apart. Remove duplicates first.
- **Unnoticed collapse.** Check how much the vectors vary from one photo to another. If the variation goes towards zero, it has happened.
- **Test photos in training.** Even without labels, if the network has already seen the test photos the result is a little inflated. Here we did it for simplicity. In a real project keep them out.
- **Comparisons without a control.** Without the "untrained network" row you would have credited training with the architecture's merit too.

## Key terms

| Term | What it means |
|---|---|
| Self-supervised learning | Learning from an exercise whose solution is already in the data |
| View | A modified version of the same photo |
| SimCLR | The method that recognises the twin among many photos |
| Collapse | When the network gives the same answer to everything |
| Student and teacher | Two copies of the network: one learns, the other follows it slowly |
| DINO | A family of models trained with student and teacher |
| MAE | A model that learns by rebuilding the hidden parts |
| Linear probe | A linear classifier used as an exam for the features |
| Head | The final part, used in training and then thrown away |

## Exercise: The pieces of MAE and DINO

Build three components of the models that learn without labels: the mask that hides the patches, the teacher that follows the student, the exam that judges the features.

- **`random_mask`** keeps a random part of the patches of each photo and remembers how to put everything back in order. *Hint: give each patch a random number and sort with `argsort`: the first `keep` stay visible. The `argsort` of that order is the way back.*
- **`rebuild`** rebuilds the full row, with the same "something is missing here" vector in each hole. *Hint: put the visible patches first and then the vectors of the holes, and reorder with `gather`.*
- **`ema_update`** moves the teacher's weights slightly towards the student's. *Hint: work in place with `mul_` and `add_`. The batch normalization statistics (`buffers`) are copied.*
- **`knn_accuracy`** classifies each photo with a vote among the `k` most similar. No training. *Hint: normalise the vectors, use `topk`, then count the votes with `F.one_hot(...).sum(1)`.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 38
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** The teacher has a weight worth 10, the student the same weight at 20. What is the teacher's weight after one step with 0.9 and 0.1? And after two, if the student stays at 20? *Hint: apply the formula twice.*
2. **A wrong transformation.** Add to `view` a rotation of 180 degrees half of the time. Which digits does it start to confuse? *Hint: `x.flip(2, 3)`, and think of 6 and 9.*
3. **The detail of the head.** Redo the exam using `head(encoder(X))` in place of `encoder(X)`. Better or worse? *Hint: create `nn.Sequential(encoder, head)` and pass it to `describe`.*
4. **How much to hide.** In step 6 try covering 25% and 90%. In which case does the error get closest to that of the average digit? *Hint: change `share`.*

**Done when** you have taken a specialist dataset, compared the vectors of CLIP, of DINO and of a model trained with labels using 1, 5 and 20 examples per class, and have a chart with the variability between tries and a written recommendation.

## Check your understanding

**1. In self-supervised training where does the right answer come from?**

- **A.** From a group of annotators
- **B.** From the data itself: for example, which view is the twin of this one
- **C.** From a larger model

<details>
<summary>Answer</summary>

**B.** We are the ones creating the two views, so we already know they come from the same photo.

</details>

**2. You must tell unripe from ripe tomatoes. Which transformation is dangerous?**

- **A.** Mirroring the photo
- **B.** Moving the crop
- **C.** Changing the colours a lot

<details>
<summary>Answer</summary>

**C.** The network learns to ignore everything that changes between the two views. Here it would ignore colour, which is exactly the answer.

</details>

**3. The network gives the same vector to all photos. What is it called, and what prevents it in the contrastive method?**

- **A.** Collapse; the other photos prevent it, because they must stay far away
- **B.** Overfitting; dropout prevents it
- **C.** Drift; the teacher prevents it

<details>
<summary>Answer</summary>

**A.** If everything is equal you can no longer recognise the twin among the others, and the loss rises.

</details>

**4. How is an encoder trained without labels evaluated?**

- **A.** By looking at whether the loss is low
- **B.** By counting its weights
- **C.** By freezing it and training a linear classifier on top with a few labels

<details>
<summary>Answer</summary>

**C.** It is called a linear probe: if a straight line is enough to separate the classes, the features are good.

</details>

**5. You have 50,000 unlabelled microscope photos and 300 labelled ones. Where do you start?**

- **A.** A network from scratch on the 300
- **B.** DINO already trained and frozen, and only if that is not enough you continue training on the 50,000
- **C.** Labelling all 50,000

<details>
<summary>Answer</summary>

**B.** The first step costs an afternoon and is often enough. The second is for when the domain is very different from common photos.

</details>

## Go deeper

- [A Simple Framework for Contrastive Learning (SimCLR)](https://arxiv.org/abs/2002.05709)
- [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377)
- [DINOv3](https://github.com/facebookresearch/dinov3)

---

[← 37. CLIP: recognising what you can describe](../37-clip-open-vocabulary/README.md) &nbsp;·&nbsp; [39. Diffusion models: creating images from noise →](../39-diffusion/README.md)
