[Computer Vision Engineer from scratch](../../../README.md) / [Detection, segmentation and tracking](../README.md)

# Measuring a detector: AP, mAP and what they hide

A detector can be wrong in five different ways. You compute AP with pen and paper, discover why the same model can be worth 0.93 or 0.34 and learn to choose with the numbers the customer needs.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 130 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/25-detection-metrics/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/detection-metrics)

## Why you need it

You tried two detectors to count the parts on a belt. The first has "mAP 0.63", the second "mAP 0.46". Do you choose the first?

Perhaps not. The first misses 30% of the parts, but when it finds one the box is perfect. The second finds almost all of them, with slightly rough boxes. For **counting** you need the second, no question. The higher number was the wrong choice.

With a classifier it was easy: the answer is right or not. A detector can be wrong in many ways.

![Five kinds of mistake, with five different remedies](figures/errors.en.svg)

*White the real object, red the mistake.*

In this lesson you compute by hand the most used measure, **AP**. Then you put it in difficulty, to discover what it says and what it keeps quiet about. In the end you will be able to read the results table of any paper, and above all you will know which numbers to ask for in your problem.

## How it works

### First question: which boxes are right?

Let us take a small case: four real objects and six guesses, each with its confidence.

![White the four real objects, dashed the six guesses](figures/example.en.svg)

*The guesses are in order of confidence, starting from the most confident.*

You go from the most confident to the least. For each you look for the real object, among those **not yet taken**, with which it has the highest IoU. If the IoU is at least 0.5 the guess is right and the object is taken. Otherwise it is wrong.

The "not yet taken" rule explains number 3: the box is good, but guess 1 has already found that object. It is a duplicate, and counts as an error. Number 6 touches a real object, but too little.

### Second question: precision and recall

- **Precision**: of the boxes I gave, how many are right?
- **Recall**: of the real objects, how many did I find?

$$\text{precision} = \frac{\text{right}}{\text{boxes given}} \qquad \text{recall} = \frac{\text{right}}{\text{real objects}}$$

They pull against each other. If you give only the surest boxes precision is high, but you miss objects. If you give them all recall rises, and so do the errors.

So there is not **one** value of precision and recall: there is one for each threshold. We go down the list and compute them after each guess:

| Guess | Outcome | Precision | Recall |
|---|---|---|---|
| 1 | right | 1/1 = 1.00 | 1/4 = 0.25 |
| 2 | right | 2/2 = 1.00 | 2/4 = 0.50 |
| 3 | duplicate | 2/3 = 0.67 | 0.50 |
| 4 | nothing there | 2/4 = 0.50 | 0.50 |
| 5 | right | 3/5 = 0.60 | 3/4 = 0.75 |
| 6 | too far off | 3/6 = 0.50 | 0.75 |

### A single number: AP

We put recall on the horizontal axis and precision on the vertical one. **Average Precision** is the area under the curve.

![Precision and recall after each guess: AP is the blue area](figures/curve.en.svg)

*The area stops at 0.75 because one object was never found.*

By convention, at each recall you take the best precision **from there onwards**: that is why the second step is flat at 0.60. The sum is easy, they are two rectangles:

$$\text{AP} = 0.50 \times 1.00 + 0.25 \times 0.60 = 0.65$$

AP is 1 only if you find everything and no error is more confident than a right answer. In practice it judges **the order**: it rewards a model that is sure when it is right and unsure when it is wrong.

### The abbreviations you will meet

- **AP50**: a box is right if the IoU is at least 0.5.
- **AP75**: it takes at least 0.75, that is a well-made box.
- **AP50-95**: the average of ten APs, with required IoU of 0.5, 0.55, up to 0.95. It is the main measure of the COCO dataset, and almost always the one simply called "mAP" or "AP".
- **mAP**: the *m* stands for *mean*, the average over the classes.
- **APs, APm, APl**: only on small, medium or large objects.

A model with mAP50-95 of 0.55 is excellent on COCO: do not read it as "it gets 55% right".

## Build it

### Step 1: deciding what is right

`verdicts` applies the rule above. `np.where(taken, -1, …)` puts −1 in place of the objects already taken, so nobody can choose them again.

```python
import numpy as np
rng = np.random.default_rng(0)

def iou(a, b):
    """Boxes x1, y1, x2, y2: (n, 4) and (m, 4) -> (n, m)"""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(-1)
    area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return shared / (area(a)[:, None] + area(b)[None] - shared)

real = np.array([[10, 10, 50, 50], [60, 10, 100, 50], [10, 60, 50, 100], [60, 60, 100, 100.]])
guess = np.array([[11, 10, 51, 50], [61, 12, 101, 52], [12, 11, 52, 51], [120, 80, 150, 110],
                  [10, 65, 50, 105], [75, 75, 115, 115.]])
score = np.array([0.95, 0.90, 0.80, 0.70, 0.60, 0.30])

def verdicts(guess, score, real, limit=0.5):
    """True for each guess that finds an object nobody has found yet, best confidence first"""
    taken, right = np.zeros(len(real), bool), []
    for i in np.argsort(-score, kind="stable"):
        overlap = np.where(taken, -1, iou(guess[i][None], real)[0])
        best = overlap.argmax()
        right.append(overlap[best] >= limit)
        if right[-1]:
            taken[best] = True                                   # an object counts only once
    return np.array(right, bool)

right = verdicts(guess, score, real)
for n, (s, ok) in enumerate(zip(score, right), 1):
    hits = right[:n].sum()
    print(f"{s:.2f} {'right' if ok else 'wrong':<6}",
          f"precision {hits}/{n} = {hits / n:.2f} | recall {hits}/4 = {hits / 4:.2f}")
```
```text
0.95 right  precision 1/1 = 1.00 | recall 1/4 = 0.25
0.90 right  precision 2/2 = 1.00 | recall 2/4 = 0.50
0.80 wrong  precision 2/3 = 0.67 | recall 2/4 = 0.50
0.70 wrong  precision 2/4 = 0.50 | recall 2/4 = 0.50
0.60 right  precision 3/5 = 0.60 | recall 3/4 = 0.75
0.30 wrong  precision 3/6 = 0.50 | recall 3/4 = 0.75
```

It is the table we made by hand.

### Step 2: the area

`np.maximum.accumulate` keeps the maximum met so far. Applied to the list in reverse, it gives the best precision "from there onwards".

```python
def average_precision(right, total):
    """Area under the precision-recall curve; `right` is ordered by confidence"""
    hits = np.cumsum(right)
    recall, precision = hits / total, hits / np.arange(1, len(right) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]     # the best from here onwards
    return (np.diff(recall, prepend=0) * precision).sum()

print(f"AP of the example: {average_precision(right, 4):.3f}")
```
```text
AP of the example: 0.650
```

### Step 3: two detectors with opposite faults

Now 200 photos with 5 objects each. We make up two detectors: one misses 30% of the objects but has almost perfect boxes, the other misses 3% but its boxes shake by a few pixels. In addition, both give one false alarm per photo.

Mind `evaluate`: matches are made **photo by photo**, but the ranking by confidence is **one for the whole dataset**. Computing an AP per photo and then averaging is a common mistake, and gives another number.

```python
def boxes(n, small=30, large=80):
    c, side = rng.uniform(50, 450, (n, 2)), rng.uniform(small, large, (n, 2))
    return np.c_[c - side / 2, c + side / 2]

truth = [boxes(5) for _ in range(200)]                           # 200 photos, 5 objects each

def detector(misses, wobble):
    """A made-up detector: how many objects it misses, how imprecise its boxes are"""
    out = []
    for real in truth:
        seen = real[rng.random(len(real)) > misses]
        found = seen + rng.normal(0, wobble, seen.shape)
        lost = boxes(1)                                          # one false alarm per photo
        out.append((np.r_[found, lost],
                    np.r_[rng.uniform(0.4, 1, len(found)), rng.uniform(0, 0.7, 1)]))
    return out

def evaluate(guesses, limit, truth=truth):
    """AP over the whole dataset: matches are photo by photo, the ranking is for all together"""
    score, right = [], []
    for (g, s), real in zip(guesses, truth):
        score.append(np.sort(s)[::-1])
        right.append(verdicts(g, s, real, limit))
    order = np.argsort(-np.concatenate(score), kind="stable")
    return average_precision(np.concatenate(right)[order], sum(map(len, truth)))

LIMITS = np.arange(0.5, 1.0, 0.05)
careful, sloppy = detector(0.30, 0.8), detector(0.03, 4.5)
for name, d in (("misses 30%, exact boxes", careful), ("misses 3%, rough boxes ", sloppy)):
    ap = [evaluate(d, limit) for limit in LIMITS]
    print(f"{name} | AP50 {ap[0]:.2f} | AP75 {ap[5]:.2f} | AP50-95 {np.mean(ap):.2f}")
```
```text
misses 30%, exact boxes | AP50 0.67 | AP75 0.67 | AP50-95 0.63
misses 3%, rough boxes  | AP50 0.93 | AP75 0.34 | AP50-95 0.46
```

![The best one depends on how precise the boxes must be](figures/faults.en.svg)

*The two curves cross: there is no "best" without saying for what.*

If you look at AP50 the second wins, if you look at AP50-95 the first wins. Both are right. To count parts an IoU of 0.5 is enough. To guide an arm that grasps them you need exact boxes.

### Step 4: two traps

We propose each box twice, as happens if you forget NMS. Then, separately, we remove the boxes with confidence below 0.6 before computing.

```python
twice = [(np.r_[g, g + 0.5], np.r_[s, s - 0.001]) for g, s in sloppy]
cut = [(g[s > 0.6], s[s > 0.6]) for g, s in sloppy]
print(f"as it is:                 {evaluate(sloppy, 0.5):.2f}")
print(f"every box proposed twice: {evaluate(twice, 0.5):.2f}")
print(f"cut at confidence 0.6:     {evaluate(cut, 0.5):.2f}")
```
```text
as it is:                 0.93
every box proposed twice: 0.47
cut at confidence 0.6:     0.63
```

![Cutting the uncertain boxes loses part of the area](figures/cutting.en.svg)

*The same detector, before and after the cut.*

The duplicates halve the result. The cut loses 30 points, even though the model is identical: if two papers report different numbers for the same model, this is often the cause. To measure AP a very low threshold is used, usually 0.001. The real threshold is chosen **afterwards**.

### Step 5: what the customer will see

In use there will be a single threshold. Let us choose it by looking at the numbers that matter.

```python
def in_use(guesses, threshold, truth=truth):
    """What the customer will see, once a threshold is chosen"""
    hits = false = 0
    for (g, s), real in zip(guesses, truth):
        ok = verdicts(g[s > threshold], s[s > threshold], real)
        hits, false = hits + ok.sum(), false + (~ok).sum()
    return hits / sum(map(len, truth)), hits / (hits + false), false

print("threshold   recall   precision   false alarms")
for threshold in (0.2, 0.4, 0.5, 0.6, 0.7):
    r, p, false = in_use(sloppy, threshold)
    print(f"{threshold:>9} {r:>8.0%} {p:>11.0%} {false:>14}")
```
```text
threshold   recall   precision   false alarms
      0.2      96%         86%            151
      0.4      96%         91%             96
      0.5      83%         92%             69
      0.6      64%         95%             37
      0.7      49%        100%              2
```

Going from 0.2 to 0.4 removes 55 false alarms without losing anything: it is free. From there on every false alarm less is paid for in missed objects. Going up to 0.7 removes almost all of them, but loses half the objects.

### Step 6: small objects

The same 2-pixel error, on large objects and on small ones.

```python
truth_small = [boxes(5, 8, 16) for _ in range(200)]              # the same scenes, seen from far
def shaky(truth, wobble):
    return [(r + rng.normal(0, wobble, r.shape), rng.uniform(0.4, 1, len(r))) for r in truth]

for name, t in (("large objects", truth), ("small objects", truth_small)):
    print(f"{name}: boxes off by 2 pixels, AP50 {evaluate(shaky(t, 2), 0.5, t):.2f}",
          f"| AP75 {evaluate(shaky(t, 2), 0.75, t):.2f}")
```
```text
large objects: boxes off by 2 pixels, AP50 1.00 | AP75 0.98
small objects: boxes off by 2 pixels, AP50 0.60 | AP75 0.01
```

![The same 2-pixel shift weighs far more on a small object](figures/small.en.svg)

*In both cases the box is moved by 2 pixels across and 2 down.*

If your objects are small, a low mAP may mean that the model finds them very well and the ruler is too strict. Look at the photos before worrying.

Run it: `python learn.py run 25`.

## In production

### Using a library

The computation you wrote is for understanding. For official results use a library already verified, so your numbers can be compared with other people's:

```python
from torchmetrics.detection import MeanAveragePrecision

metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
for photos, targets in test_loader:
    metric.update(model(photos), targets)      # lists of dicts: boxes, scores, labels
result = metric.compute()
print(result["map"], result["map_50"], result["map_small"], result["map_per_class"])
```

Small differences in the third decimal are normal: COCO reads the curve at 101 points instead of computing the exact area.

### From the model to the customer

Three different numbers, for three questions:

| Question | Number |
|---|---|
| Which model is better? | mAP, on the same test and with the same settings |
| Where do I need to work? | How many errors by type, by class, by size, by condition |
| Do we install it? | Missed objects and false alarms **per hour**, at the chosen threshold |

The last row changes decisions. A camera at 25 frames per second produces 90,000 photos an hour. A precision "of 99.9%" sounds good, but if there is one false alarm every thousand photos that is 90 an hour: after a day someone will switch the system off.

The remedy is often outside the model: raising the alarm only if the object stays for ten frames in a row, as you will see in the lesson on tracking.

### Choosing the threshold with costs

If you know what each kind of error costs, the threshold is chosen with a sum. We use the table of step 5, where there are 1,000 real objects.

- **A missed defect costs 10 euros, a false alarm 1 euro.** With threshold 0.4 you miss about 40 objects and have 96 false alarms: $40 \times 10 + 96 = 496$ euros. With threshold 0.6 you miss about 360 and have 37 false alarms: almost 3,640 euros. Better 0.4.
- **The other way round, a false alarm costs 10 euros and a missed object 1.** With threshold 0.4 it comes to $40 + 960 = 1{,}000$ euros, with threshold 0.7 about $510 + 20 = 530$. Better 0.7.

The model is the same, and so are the results. What changes the decision is only the price of the errors, and whoever wrote the code does not know that price. Ask those who will use the system, even if they answer with an estimate: "a faulty part delivered is as bad as twenty useless checks" is enough to choose.

If nobody can answer, show three different thresholds on the same video. Looking at the real mistakes, the preference comes out in five minutes.

### Sorting the mistakes

Take 100 mistakes at random and assign each to one of the five types seen at the beginning. Each type has its remedy:

- **missed**: more photos of those cases, higher resolution, missing annotations;
- **false alarms**: photos without objects, with the things that mislead it;
- **imprecise**: clearer annotation rules, a loss based on IoU;
- **duplicates**: NMS to be adjusted;
- **wrong class**: classes too similar, to be merged or better defined.

The **TIDE** library does this sorting on its own and estimates how many points of mAP you would gain by solving each group. It is the fastest way to decide what to do on Monday morning.

### Is a change real or luck?

If mAP goes from 0.512 to 0.518, is the test large enough to tell them apart? Recompute the difference on a thousand samples of photos drawn at random **with repetition** from the test, that is with the bootstrap you saw in statistics. If a large share of the results is negative, you do not have an improvement yet.

## Where it breaks

- **Comparing mAP across different datasets.** 0.55 on COCO and 0.90 on your dataset say nothing about each other: the difficulty changes.
- **Choosing the threshold on the test.** The result will look better than what you will get. The threshold is chosen on validation.
- **Looking only at the average over classes.** A mAP of 0.70 can hide a class at 0.20, perhaps the most important one.
- **Confusing AP50 and AP50-95.** They are very different numbers for the same model. Always write which one you are using.
- **Wrong annotations in the test.** If an object is not annotated, finding it counts as an error. Look at the most confident false alarms: often the model is right.
- **Thresholds copied from another model.** A confidence of 0.5 does not mean the same thing in two models. It must be chosen again at every training.

## Key terms

| Term | What it means |
|---|---|
| Precision | How many of the boxes given are right |
| Recall | How many of the real objects were found |
| Precision-recall curve | The two measures at all possible thresholds |
| AP | The area under that curve, for one class |
| mAP | The average of AP over the classes |
| AP50, AP75 | AP when an IoU of at least 0.5 or 0.75 is asked |
| AP50-95 | The average over ten levels of required IoU |
| Duplicate | A second box on an object already found |
| False alarms per hour | What matters to those who will use the system |
| TIDE | A tool that sorts mistakes by type |

## Exercise: Give every mistake a name

Two detectors with the same mark can be wrong in opposite ways: one sees objects that are not there, the other sees them but draws loose boxes. Until you know which one you have, you do not know what to fix. The `iou` function is ready.

- **`diagnose`** visits the predictions from the most to the least confident and gives each a label: right, duplicate, wrong class, loose box, background. It also counts the objects nobody found. *Hint: compute the table of all the IoUs just once, keep a set of the objects already matched, and check the cases in the order in which they are written.*
- **`false_alarms_per_hour`** turns the mistakes into the number that matters to those who use the system. *Hint: number of frames divided by fps gives the seconds, divided by 3,600 the hours.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 25
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Three real objects, four guesses in order of confidence: right, wrong, right, right. What is AP? *Hint: the precisions are 1, 1/2, 2/3 and 3/4. At each recall take the best from there onwards.*
2. **Order matters.** In step 1 swap the confidences of guesses 3 and 5. What does AP become? *Hint: the boxes are the same, only the order changes.*
3. **Improving confidence.** In step 3 give the false alarms of the imprecise detector a maximum confidence of 0.4. How much does AP50 rise? *Hint: change the second `rng.uniform` in `detector`.*
4. **False alarms per hour.** With the table of step 5, how many would you have in an hour at one photo per second, with threshold 0.5? *Hint: the 69 false alarms are on 200 photos.*

**Done when** you have taken a real detector, have the table with AP50, AP50-95, APs, recall and false alarms per hour, have sorted 100 mistakes by type, and can explain to someone outside the field which threshold you chose and why.

## Check your understanding

**1. Two very confident boxes fall on the same object. How do they count?**

- **A.** One right and one wrong
- **B.** Two right
- **C.** Neither

<details>
<summary>Answer</summary>

**A.** An object can be found only once. The second box is a duplicate and counts as a false alarm.

</details>

**2. A model has AP50 0.93 and AP75 0.34. What do you conclude?**

- **A.** It misses many objects
- **B.** It finds the objects, but the boxes are imprecise
- **C.** It mixes up the classes

<details>
<summary>Answer</summary>

**B.** When only an IoU of 0.5 is asked it does very well, when 0.75 is asked it collapses: the fault is in how precise the boxes are.

</details>

**3. Before computing AP you keep only the boxes with confidence above 0.6. What happens?**

- **A.** AP rises, because there are fewer false alarms
- **B.** AP does not change
- **C.** AP falls, because part of the curve is lost

<details>
<summary>Answer</summary>

**C.** AP evaluates all thresholds together. If you cut first, objects found with little confidence count as missed.

</details>

**4. The same 2-pixel error lowers AP a lot on small objects. Why?**

- **A.** Because IoU is measured in proportion to size
- **B.** Because small objects matter less
- **C.** Because the confidence is lower

<details>
<summary>Answer</summary>

**A.** On 40 pixels, 2 are not much and the IoU stays 0.82. On 10 they are a fifth of the side, and the IoU falls to 0.47.

</details>

**5. What number do you bring to the person who must decide whether to install the system?**

- **A.** mAP50-95
- **B.** The validation loss
- **C.** How many objects it finds and how many false alarms it gives per hour, at the chosen threshold

<details>
<summary>Answer</summary>

**C.** mAP is for comparing models. In use there will be a single threshold, and what counts are the errors people will see.

</details>

## Go deeper

- [COCO: how detections are evaluated](https://cocodataset.org/#detection-eval)
- [TIDE: A General Toolbox for Identifying Object Detection Errors](https://arxiv.org/abs/2008.08115)
- [TorchMetrics: Mean Average Precision](https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision.html)

---

[← 24. Object detection: finding objects and saying where they are](../24-object-detection/README.md) &nbsp;·&nbsp; [26. Segmentation: an answer for every pixel →](../26-segmentation/README.md)
