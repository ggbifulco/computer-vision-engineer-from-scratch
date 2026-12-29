[Computer Vision Engineer from scratch](../../../README.md) / [Detection, segmentation and tracking](../README.md)

# Finding defects with few defective photos

In a factory you have thousands of good pieces and almost no defects to show the network. You build a quality check that learns only from the good pieces and points to where to look.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/28-visual-anomaly/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/visual-anomaly)

## Why you need it

A biscuit factory wants to stop the broken or burnt ones before they end up in the box. It makes a hundred thousand a day. The first request looks easy: "Train a network that recognises defects". Then you ask for photos of the defects, and they give you eleven.

It is the normal situation in industry. The lines work well, so defects are rare. And they are all different: tomorrow a screw that fell into the dough will leave a mark nobody has ever seen.

![One good biscuit and four defective ones](figures/gallery.en.svg)

*Of good biscuits you have as many as you want. Of the others almost none.*

The solution is to change the question. Not "which defect is it?", but **"does it look like a good piece?"**. It is called **anomaly detection**. In this lesson you build a system that learns from 200 good biscuits and from **no** defects. In the end it stops 96% of the defective ones and points to where to look.

## How it works

### The first attempt: the average biscuit

Average 200 good photos and look at how far each new photo is from it. It sounds reasonable, but it does not work.

![The average erases what changes from one piece to the next](figures/average.en.svg)

*This biscuit is good. And yet the difference is red everywhere.*

The holes are never in the same place, so in the average they become a grey ring. Every biscuit is different from the average, even the perfect ones. Comparing pixel with pixel is fine only if the pieces are identical and still in the same position, like certain printed circuits.

### The right idea: describe, then look for a similar one

Two changes are needed.

**First: not pixels, but descriptions.** A convolutional network turns each area of the photo into a list of numbers that sums up its appearance: edges, spots, texture. They are the **features** you know from the previous lessons. Two areas with the same appearance have similar numbers even if they are in different places.

**Second: not an average, but a memory.** Keep the descriptions of all the good areas. For a new area look for the most similar one. If you find a close one, it is normal. If the closest is far away, you have never seen anything like it.

![Each area looks for its lookalike among the good ones](figures/memory.en.svg)

*The green area has many lookalikes. The red one, on the crack, is alone.*

In formulas, the score of an area $h$ is the distance from the closest one in the memory $M$:

$$s(h) = \min_{m \in M} \lVert h - m \rVert$$

The score of the photo is that of its worst area, that is the maximum. A crack takes up 1% of the biscuit: if you averaged the areas it would disappear.

This method is called **PatchCore**. It is from 2021, needs no training on your pieces, and is still one of the first to try.

### A network that has never seen biscuits

Where does the network that describes the areas come from? From another job. Usually a model trained on millions of photos of anything is used, because edges and textures are useful everywhere. It is the same reason transfer learning works. Here, to be able to run everything in a minute, we train a tiny one to recognise geometric drawings.

### Measuring without choosing a threshold

To compare the methods we use the **AUROC**. Take a defective piece and a good one at random: with what probability does the defective one have the higher score? 1 is perfect, 0.5 is tossing a coin.

## Build it

### Step 1: the biscuit line

Round biscuits with 8 holes, shifted and turned at random, with a grain that is always different. Four defects. To learn we use **only the 200 good ones**; the defects appear only in the exam.

```python
import numpy as np
import torch
from scipy import ndimage
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)
rng = np.random.default_rng(0)
S = 64
yy, xx = np.mgrid[:S, :S]

def biscuit(defect=None):
    """A round biscuit with 8 holes, never in the same place. Returns photo and defect mask"""
    cx, cy, turn = 32 + rng.normal(0, 1.5), 32 + rng.normal(0, 1.5), rng.uniform(0, 2 * np.pi)
    far = np.hypot(xx - cx, yy - cy)
    grain = ndimage.gaussian_filter(rng.normal(0, 1, (S, S)), 1.5)
    img = 0.15 + 0.55 * (far < 25) + 0.2 * grain
    mask = np.zeros((S, S), bool)
    around = turn + np.arange(8) * np.pi / 4
    holes = list(zip(cx + 14 * np.cos(around), cy + 14 * np.sin(around)))
    if defect == "missing hole": holes = holes[1:]
    for hx, hy in holes: img[np.hypot(xx - hx, yy - hy) < 2.2] = 0.3
    a = rng.uniform(0, 2 * np.pi); px, py = cx + 12 * np.cos(a), cy + 12 * np.sin(a)
    if defect == "crack":
        b = rng.uniform(0, np.pi)
        along = (xx - px) * np.cos(b) + (yy - py) * np.sin(b)
        across = (yy - py) * np.cos(b) - (xx - px) * np.sin(b)
        mask = (abs(across) < 0.8) & (abs(along) < 9)
        img[mask] = 0.35
    if defect == "burn":
        mask = np.hypot(xx - px, yy - py) < 5; img[mask] -= 0.2
    if defect == "bite":
        px, py = cx + 25 * np.cos(a), cy + 25 * np.sin(a)
        mask = (np.hypot(xx - px, yy - py) < 7) & (far < 25); img[mask] = 0.15
    return (img + rng.normal(0, 0.02, (S, S))).astype(np.float32), mask

DEFECTS = ["crack", "burn", "bite", "missing hole"]
good = np.stack([biscuit()[0] for _ in range(200)])
test = [(k, *biscuit(k)) for k in [None] * 100 + DEFECTS * 25]
kinds = np.array([k or "good" for k, _, _ in test]); photos = np.stack([p for _, p, _ in test])
print(f"{len(good)} good biscuits to learn from, {len(test)} to examine")
```
```text
200 good biscuits to learn from, 200 to examine
```

### Step 2: the average, to have something to compare with

We try the difference from the average biscuit, first adding up all the pixels, then looking only at the worst one.

```python
def report(name, score):
    parts = []
    for k in DEFECTS:
        use = (kinds == "good") | (kinds == k)
        parts.append(f"{k} {roc_auc_score(kinds[use] != 'good', score[use]):.2f}")
    print(f"{name:<18}", " | ".join(parts))

average = good.mean(0)
report("average biscuit", abs(photos - average).mean((1, 2)))
report("same, worst pixel", abs(photos - average).max((1, 2)))
```
```text
average biscuit    crack 0.63 | burn 0.55 | bite 0.66 | missing hole 0.48
same, worst pixel  crack 0.60 | burn 0.64 | bite 0.75 | missing hole 0.51
```

Values around 0.6: little better than a coin. Keep them in mind, it is the mark to beat.

### Step 3: a network taken from another job

`Eye` learns to tell eight kinds of drawing apart: lines, circles, squares, spots. No biscuits. We are not interested in its answers, but in what it learnt to see in order to give them.

```python
class Eye(nn.Module):
    """A small network trained on another job: it will only lend us its features"""
    def __init__(self, classes=8, c=24):
        super().__init__()
        layer = lambda i, o, step: nn.Sequential(nn.Conv2d(i, o, 3, step, 1, bias=False),
                                                 nn.BatchNorm2d(o), nn.ReLU())
        self.a, self.b = nn.Sequential(layer(1, c, 1), layer(c, c, 2)), layer(c, 2 * c, 2)
        self.last = nn.Linear(2 * c, classes)
    def forward(self, x): return self.last(self.b(self.a(x)).mean((2, 3)))

def shapes(n):
    """Eight kinds of drawing that have nothing to do with biscuits"""
    kind, out = rng.integers(0, 8, n), []
    for k in kind:
        a, w, (px, py) = rng.uniform(0, np.pi), rng.uniform(5, 12), rng.uniform(20, 44, 2)
        along = xx * np.cos(a) + yy * np.sin(a)
        far = np.hypot(xx - px, yy - py)
        img = [np.sin(along * 6 / w) > 0, np.sin(along * 6 / w) > 0.9, far < w, abs(far - w) < 1.5,
               (abs(xx - px) < w) & (abs(yy - py) < w), along > along.mean(),
               (np.sin(xx * 6 / w) > 0.5) & (np.sin(yy * 6 / w) > 0.5),
               ndimage.gaussian_filter(rng.normal(0, 1, (S, S)), 2) > 0][k]
        img = 0.5 + rng.choice([-1, 1]) * rng.uniform(0.2, 0.5) * img
        out.append(img + rng.normal(0, 0.03, (S, S)))
    return torch.tensor(np.stack(out), dtype=torch.float32)[:, None], torch.tensor(kind)

eye, (Z, k) = Eye(), shapes(1600)
opt = torch.optim.AdamW(eye.parameters(), lr=3e-3)
for _ in range(8):
    for i in torch.randperm(len(Z)).split(32):
        loss = F.cross_entropy(eye(Z[i]), k[i]); opt.zero_grad(); loss.backward(); opt.step()
eye.eval()
Zt, kt = shapes(300)
own = (eye(Zt).argmax(1) == kt).float().mean()
print(f"on its own job the network is right {own:.0%} of the times")
```
```text
on its own job the network is right 92% of the times
```

### Step 4: the memory of the good pieces

`patches` takes the features of two levels: `a` sees the fine details, `b` a little context. It places them side by side, and each photo becomes a grid of 32 × 32 descriptions of 72 numbers. With 200 photos that makes 204,800 descriptions.

```python
@torch.no_grad()
def patches(photos):
    """Each photo becomes 32 x 32 descriptions: fine details plus what is around them"""
    x = torch.tensor(photos)[:, None]
    a = eye.a(x); b = eye.b(a)
    h = torch.cat([a, F.interpolate(b, size=32, mode="bilinear")], 1)
    return F.avg_pool2d(h, 3, 1, 1).permute(0, 2, 3, 1)          # n, 32, 32, 72 numbers

memory = patches(good).reshape(-1, 72)
print("descriptions of good biscuits:", tuple(memory.shape))

def distances(photos, memory):
    """For each patch, how far the most similar good patch is"""
    h = patches(photos)
    d = [torch.cdist(q.reshape(-1, 72), memory).min(1).values for q in h]
    return torch.stack(d).reshape(-1, 32, 32).numpy()

some = memory[torch.randperm(len(memory))[:4000]]                # 2%: comparing with all is slow
heat = distances(photos, some)
report("nearest good patch", heat.max((1, 2)))
```
```text
descriptions of good biscuits: (204800, 72)
nearest good patch crack 0.97 | burn 0.99 | bite 0.93 | missing hole 0.36
```

The crack goes from 0.63 to 0.97, the burn from 0.55 to 0.99. And the network has never seen either biscuits or defects.

But look at the last number: **missing hole 0.36**. Worse than a coin. We will come back to it shortly.

### Step 5: a small but complete memory

Comparing each area with 200,000 descriptions is slow, and almost all of them repeat: half are "normal dough". We keep a few, well chosen. `coreset` each time takes the description farthest from those already chosen, so it also covers the good but rare cases, such as the edge.

```python
def coreset(memory, n):
    """Choose n descriptions that cover all the others: each time take the farthest one"""
    chosen = [0]; d = torch.cdist(memory, memory[:1])[:, 0]
    for _ in range(n - 1):
        chosen.append(d.argmax().item())
        d = torch.minimum(d, torch.cdist(memory, memory[chosen[-1:]])[:, 0])
    return memory[chosen]

pool = memory[torch.randperm(len(memory))[:40000]]
seen = kinds != "missing hole"                                   # the defects a patch can show
for n in (100, 1000):
    for name, m in (("at random", pool[:n]), ("well spread", coreset(pool, n))):
        s = distances(photos[seen], m).max((1, 2))
        print(f"{n:>4} descriptions {name:<11} AUROC {roc_auc_score(kinds[seen] != 'good', s):.2f}")
best = m
heat = distances(photos, best)
report("well spread, 1000", heat.max((1, 2)))
```
```text
 100 descriptions at random   AUROC 0.91
 100 descriptions well spread AUROC 0.97
1000 descriptions at random   AUROC 0.90
1000 descriptions well spread AUROC 0.99
well spread, 1000  crack 1.00 | burn 1.00 | bite 0.98 | missing hole 0.49
```

With 100 random descriptions you get 0.91, with 100 well-spread ones 0.97. A thousand well spread, 0.5% of the total, give 0.99.

![The system shows where to look, except when something is missing](figures/heat.en.svg)

*Nobody ever told the network where the defects were.*

The map is half the value of the system. Whoever checks does not just receive "reject", they also see the point, and can say at once whether it is a mistake.

### Step 6: choosing the threshold

AUROC is for comparing. In a factory you need a yes or a no. We choose the threshold using **only good pieces never seen before**: if I accept 1% of false alarms, I take the value exceeded by 1% of them.

```python
spare = np.stack([biscuit()[0] for _ in range(300)])             # good ones never seen before
normal = distances(spare, best).max((1, 2))
score = heat.max((1, 2))
for wanted in (0.05, 0.01):
    limit = np.quantile(normal, 1 - wanted)
    false = (score[kinds == "good"] > limit).mean()
    print(f"false alarms wanted {wanted:.0%}, obtained {false:.0%} |",
          ", ".join(f"{k} {(score[kinds == k] > limit).mean():.0%}" for k in DEFECTS))
```
```text
false alarms wanted 5%, obtained 4% | crack 96%, burn 100%, bite 96%, missing hole 0%
false alarms wanted 1%, obtained 1% | crack 88%, burn 100%, bite 84%, missing hole 0%
```

![The threshold is chosen with good pieces only](figures/threshold.en.svg)

*The defective ones to the left of the line are those that escape: almost all with a hole missing.*

The false alarms obtained are those requested, so the method holds. All burns found, 88% of the cracks. Missing holes: zero.

### Step 7: what the areas cannot see

Why does the missing hole escape? Take the area where it should be: it is normal dough, identical to that between two holes. **Every area is good, the whole is wrong.** It is called a **logical anomaly**, and a system that looks at the areas one at a time cannot notice it, not even with a network a thousand times larger.

The solution is a rule: count the holes, there must be 8.

```python
def holes(photo):
    """The rule for what the patches do not see: count the dark spots inside the biscuit"""
    whole = ndimage.binary_fill_holes(ndimage.gaussian_filter(photo, 1) > 0.45)
    inside = ndimage.binary_erosion(whole, iterations=3)
    spots, _ = ndimage.label((ndimage.gaussian_filter(photo, 0.7) < 0.5) & inside)
    return int((np.bincount(spots.ravel())[1:] >= 6).sum())

n = np.array([holes(p) for p in photos])
for k in ("good", "missing hole"):
    counted = [int((n[kinds == k] == q).sum()) for q in (6, 7, 8)]
    print(f"{k:<13} photos with 6, 7, 8 holes:", counted)
limit = np.quantile(normal, 0.99)
stop = (score > limit) | (n != 8)
print("stopped:", ", ".join(f"{k} {stop[kinds == k].mean():.0%}" for k in ["good"] + DEFECTS))
```
```text
good          photos with 6, 7, 8 holes: [0, 0, 100]
missing hole  photos with 6, 7, 8 holes: [0, 25, 0]
stopped: good 1%, crack 100%, burn 100%, bite 84%, missing hole 100%
```

The rule finds all the missing holes, and by chance other cracks too, which cut or join the holes. Together they stop 96 defective ones out of 100 with 1% false alarms. Twenty lines of classic processing did what was impossible for the network. In quality control it is the norm: **a model plus rules**.

### Step 8: how many pieces are really stopped

1% of false alarms sounds small. But in a factory defects are 2 in 1,000. Let us redo the sum on 10,000 pieces, as with Bayes in the lesson on probability.

```python
def stopped(bad_rate, found, false_alarms, pieces=10000):
    bad = pieces * bad_rate
    real, wrong = bad * found, (pieces - bad) * false_alarms
    return real, wrong, real / (real + wrong)

for false in (0.05, 0.01, 0.001):
    real, wrong, share = stopped(0.002, 0.95, false)
    print(f"false alarms {false:.1%}: stopped {real + wrong:.0f} of 10,000,",
          f"really defective {share:.0%}")
```
```text
false alarms 5.0%: stopped 518 of 10,000, really defective 4%
false alarms 1.0%: stopped 119 of 10,000, really defective 16%
false alarms 0.1%: stopped 29 of 10,000, really defective 66%
```

![With rare defects, almost all the stopped pieces are good](figures/stopped.en.svg)

*With 5% false alarms, 96 stopped pieces out of 100 are good.*

It is not necessarily a disaster: if checking a piece again takes two seconds, 119 pieces are four minutes of work. But it must be said **beforehand** to those who will use the system, otherwise after a week they will switch it off.

Run it: `python learn.py run 28`.

## In production

### Light first, then the model

In quality control the result is often decided before the network. A crack lit from the front cannot be seen; with grazing light, coming from the side, it casts a shadow and is obvious. Fix the camera, cover outside light, lock exposure and white balance. A day spent on the lights is worth more than a month on the model.

### Anomalib

**Anomalib** collects dozens of methods with the same interface. With a folder of good photos, and a few defects to measure:

```python
from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Patchcore

data = Folder(name="biscuits", root="photos", normal_dir="good", abnormal_dir="defects")
model = Patchcore()
engine = Engine()
engine.fit(datamodule=data, model=model)
engine.test(datamodule=data, model=model)
```

The library changes quickly: always check the guide for the version you install.

### Which method

| Method | Idea | When |
|---|---|---|
| PatchCore | A memory of good areas | The first to try. Few pieces, no training |
| PaDiM | For each position, average and variability of the features | Pieces always in the same position |
| EfficientAD | A small network imitates a large one on good pieces only. Where it fails, there is an anomaly | You need a few milliseconds per photo |
| Autoencoder | Rebuilds the piece and looks at the difference | Easy to understand, often less precise |
| Vision-language model | "Is there anything odd in this photo?" | To explore or explain, rarely on the line |
| Classifier or segmentation | Learns the defects one by one | When you have hundreds of examples per type |

If you know a defect well and have many photos of it, **use a supervised model for that one** and keep anomaly detection for the unexpected. Together they work better.

### Be careful with benchmark scores

On the **MVTec AD** dataset many methods exceed 99% AUROC. Do not expect the same in the factory: there photos and lights are very well controlled. This is why MVTec AD 2 came out, with reflections, transparent pieces and changing light. Both forbid commercial use: they are fine for studying, not for your product.

### The memory ages

The flour supplier changes, the biscuits become a little darker, and the system stops everything. "Different from usual" does not mean "defective". Three habits are needed:

- check every day the **average score of the good pieces**. If it rises, something has changed even before the alarms start;
- add to the memory the false alarms confirmed by a person, **never automatically**;
- pass through every morning a few defective pieces kept on purpose, to check that they are still stopped.

### A case, from start to finish

The biscuits from the beginning. The case and the numbers are made up, the order of the choices is the typical one.

1. **The question to the quality team:** what costs more, a needless reject or a complaint? They answer: "Stop even 200 a day, but no burnt ones in the box".
2. **The light:** two days of trials. With grazing light the cracks become visible.
3. **The data:** 500 good biscuits, taken on five different days and from two ovens, not all in the same minute.
4. **The test:** 80 defective ones made on purpose, by breaking and burning them. They cost little and make measuring possible.
5. **The model:** PatchCore plus the rule on the holes. With 0.2% false alarms it finds 93% of the defects.
6. **Two weeks in the shadow:** the system decides, but stops nothing. It turns out that crumbs on the belt are flagged: the biscuit is cropped before being analysed.
7. **In operation:** the stopped pieces end up in a drawer, with the photo and the point highlighted. Every human judgement is saved.

## Where it breaks

- **A defect inside the memory.** If among the "good" photos there is one with a crack, for the system cracks are normal. Look at them all again, and check those farthest from the others.
- **Good ones all taken on the same day.** The system learns Tuesday's light. Collect the pieces on different days, shifts and machines.
- **Threshold chosen on the photos in the memory.** Their distance is almost zero: in production everything would be stopped.
- **Photos shrunk too much.** If a crack is one pixel wide and you halve the photo, it disappears. The smallest defect must take up at least a few pixels.
- **Average instead of maximum.** A small defect gets lost in the average of the areas.
- **Forgotten logical anomalies.** A piece missing, doubled, in the wrong place: the areas are all normal. List the errors "of the whole" with the people who make the product and write a rule for each.

## Key terms

| Term | What it means |
|---|---|
| Anomaly detection | Noticing what does not look like the normal |
| Feature | The numbers a network uses to describe an area |
| Patch | A small area of the photo |
| Memory | The descriptions of the areas of the good pieces |
| Coreset | A small group of examples that represents all the others |
| PatchCore | The method that compares each area with the memory |
| AUROC | The probability that a defective piece scores higher than a good one |
| False alarm | A good piece stopped by mistake |
| Logical anomaly | Every area is normal, the whole is not |
| In the shadow | The system decides but does not act, so it can be checked |

## Exercise: A quality check with a small memory

You have the descriptions of the areas of many good pieces. Build the system that decides whether to stop a new piece.

- **`coreset`** chooses `n` descriptions that represent all the others. Start from the first, then each time take the farthest from those already chosen. *Hint: keep for each description the distance from the closest chosen one, and update it at each round with `np.minimum`.*
- **`anomaly_map`** gives each area the distance from the closest description in memory. *Hint: use broadcasting: `patches[:, None] - memory[None]`.*
- **`choose_threshold`** finds the threshold from the scores of **good** pieces, so that at most the requested share exceeds it. *Hint: sort the scores. With 200 pieces and 1%, 2 of them can exceed it.*
- **`stopped`** predicts the day: how many pieces are stopped, and which share is really defective. *Hint: count good and defective separately.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 28
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** 5,000 pieces, 0.5% defective, the system finds 90% of them and has 2% false alarms. How many pieces does it stop, and how many are really defective? *Hint: count good and defective separately.*
2. **A dirty memory.** Put 5 cracked biscuits among the 200 good ones. How does the AUROC for cracks change? *Hint: redo steps 4 and 5.*
3. **Darker biscuits.** Take 0.08 of brightness off the good biscuits in the test. How many false alarms arrive? What would you add to the memory? *Hint: it is the new flour case.*
4. **Another rule.** Add a check on the diameter and one on the roundness of the biscuit. Which extra bites do you find? *Hint: area divided by the square of the perimeter.*

**Done when** you have built a check on a real object (caps, coins, leaves) with at least 50 good photos and 20 with defects you made, and you report defects found by type, false alarms and the maps of three mistakes.

## Check your understanding

**1. Why not train a normal "good / defective" classifier?**

- **A.** Because classifiers do not work on images
- **B.** Because you have very few defects, and tomorrow one never seen will arrive
- **C.** Because it is too slow

<details>
<summary>Answer</summary>

**B.** Learning what a good piece looks like lets you notice even defects nobody had foreseen.

</details>

**2. A piece is compared with a memory of good pieces. What does a high score mean?**

- **A.** That at least one area looks like nothing seen before
- **B.** That the piece is almost perfect
- **C.** That the photo is bright

<details>
<summary>Answer</summary>

**A.** The score is the distance from the most similar good area. Careful: "never seen" does not always mean "defective".

</details>

**3. Why does the area-based system not notice that a hole is missing?**

- **A.** Because the network is too small
- **B.** Because the threshold is too high
- **C.** Because every area, taken alone, is normal

<details>
<summary>Answer</summary>

**C.** A piece of biscuit without a hole exists in every good biscuit. It is a logical error, and you need a rule that looks at the whole.

</details>

**4. 2 pieces in 1,000 are defective and the system has 1% false alarms. Among the stopped pieces, how many are really defective?**

- **A.** About 16%
- **B.** About 99%
- **C.** About half

<details>
<summary>Answer</summary>

**A.** Out of 10,000 pieces there are 20 defective and about 100 good ones stopped by mistake.

</details>

**5. On which photos do you choose the threshold?**

- **A.** On the photos used for the memory
- **B.** On good pieces never seen before
- **C.** On the test set, until the result looks nice

<details>
<summary>Answer</summary>

**B.** The photos in the memory have almost zero distance from themselves: the threshold would be too low and you would stop everything.

</details>

## Go deeper

- [Anomalib: anomaly detection library](https://github.com/open-edge-platform/anomalib)
- [PatchCore: Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265)
- [MVTec AD: the reference dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)

---

[← 27. Tracking: following objects in a video](../27-tracking/README.md) &nbsp;·&nbsp; [29. Pose estimation: from joints to angles →](../../05-actions-3d-and-robots/29-pose-estimation/README.md)
