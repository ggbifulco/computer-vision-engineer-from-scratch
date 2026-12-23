[Computer Vision Engineer from scratch](../../../README.md) / [Locating and following](../README.md)

# mAP without mystery

How detectors are scored, and why two equal mAPs can mean different things.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/15-detection-metrics/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/detection-metrics)

## Why you need it

"mAP 52.3" does not tell the client whether the system will find pedestrians at night. Yet it is the number all detectors are compared by. Knowing how it is built serves two purposes: not being fooled, and knowing what to ask instead.

## How it works

The computation, for one class and one IoU threshold:

1. Sort all detections in the dataset by decreasing confidence.
2. Go down the list. If the box passes the IoU threshold with an object **not yet matched** it is a true positive, otherwise a false positive.
3. After each item compute precision and recall: you get a curve.
4. The area under the curve is **AP**.

The mean over classes is **mAP**. The COCO version also averages over ten IoU thresholds, from 0.50 to 0.95. Note that confidence matters only for **ordering**: mAP says nothing about the threshold you will use in production.

## Build it

AP from scratch and two detectors with opposite flaws: one misses objects, the other finds them with sloppy boxes.

```python
import numpy as np
rng = np.random.default_rng(0)

def iou(a, b):
    tl, br = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(-1); area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter)

def average_precision(dets, gts, thr):
    """dets: (image, score, box) list; gts: {image: boxes}"""
    used = {k: np.zeros(len(v), bool) for k, v in gts.items()}
    tp = []
    for img, score, box in sorted(dets, key=lambda d: -d[1]):
        o = np.where(used[img], -1, iou(box[None], gts[img])[0])    # matched objects are off the table
        j = o.argmax(); hit = o[j] >= thr
        if hit: used[img][j] = True
        tp.append(hit)
    tp = np.cumsum(tp); recall = tp / sum(map(len, gts.values())); precision = tp / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]        # envelope: best precision at this recall or more
    return float((np.diff(recall, prepend=0) * precision).sum())

def boxes(n): c, s = rng.uniform(50, 450, (n, 2)), rng.uniform(30, 80, (n, 2)); return np.c_[c - s / 2, c + s / 2]
gts = {i: boxes(5) for i in range(100)}

def detector(miss, jitter):
    out = []
    for i, g in gts.items():
        for b in g:
            if rng.random() > miss: out.append((i, rng.uniform(.5, 1), b + rng.normal(0, jitter, 4)))
        for b in boxes(1): out.append((i, rng.uniform(0, .6), b))   # some low-confidence false alarms
    return out

thresholds = np.arange(0.5, 1.0, 0.05)
for name, d in {"misses 30%, tight": detector(.30, 0.8), "misses 3%, sloppy": detector(.03, 4.5)}.items():
    ap = [average_precision(d, gts, t) for t in thresholds]
    print(f"{name}: AP50 {ap[0]:.2f}  AP75 {ap[5]:.2f}  AP50-95 {np.mean(ap):.2f}")

g = gts[0]                                                          # each duplicate ranks right below its original
once = [(0, .9 - .1 * k, b) for k, b in enumerate(g)]; twice = once + [(0, s - .01, b + .5) for _, s, b in once]
print("no duplicates", average_precision(once, {0: g}, .5), " with duplicates", round(average_precision(twice, {0: g}, .5), 2))
```

Which would you choose? The second to count people, the first to guide a robot arm. The AP50-95 ranking gives a single answer.

Run it: `python learn.py run 15`. On a laptop CPU it prints (times will differ):

```text
misses 30%, tight: AP50 0.74  AP75 0.74  AP50-95 0.69
misses 3%, sloppy: AP50 0.96  AP75 0.36  AP50-95 0.47
no duplicates 1.0  with duplicates 0.68
```

## In production

Use `pycocotools` or `torchmetrics` for numbers comparable with others. Beside mAP always report: recall at the threshold you will really use, false alarms **per hour of video** (the measure clients understand), results by object size and condition. Then break down errors: wrong class, loose box, duplicate, background, missed. Each has a different cure.

## Where it breaks

- **Filtering by confidence before computing mAP.** You cut the curve's tail and the number drops. For evaluation use a very low threshold.
- **Averaging over unbalanced classes.** A class with five examples weighs as much as one with five thousand.
- **Neighbouring frames in training and test.** Split by video, not by frame.

## Exercise: Name every mistake

Two detectors with the same mAP can fail in opposite ways. Classify each prediction as correct, duplicate, wrong class, loose box or background, and count what was missed: now you know what to fix.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 15
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Take a public detector and a small dataset and compute mAP with your code and with `pycocotools`. **Done when** the two differ by less than one point and you can explain the remainder.

## Check your understanding

**1. The same object is detected twice with IoU 0.8. How is it counted?**

- **A.** One true positive and one false positive
- **B.** Two true positives
- **C.** Two false positives

<details>
<summary>Answer</summary>

**A.** Each real object can be matched only once.

</details>

**2. High mAP@0.5 and low mAP@0.5:0.95. It means…**

- **A.** the model confuses classes
- **B.** it finds objects but boxes are loose
- **C.** objects are missed

<details>
<summary>Answer</summary>

**B.** High thresholds demand near-perfect overlap.

</details>

## Go deeper

- [COCO: Detection evaluation](https://cocodataset.org/#detection-eval)
- [TIDE: A General Toolbox for Identifying Object Detection Errors](https://arxiv.org/abs/2008.08115)

---

[← 14. Object detection: what and where](../14-object-detection/README.md) &nbsp;·&nbsp; [16. Segmentation with U-Net →](../16-segmentation/README.md)
