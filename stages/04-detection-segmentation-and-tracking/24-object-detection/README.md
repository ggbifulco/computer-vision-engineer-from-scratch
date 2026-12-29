[Computer Vision Engineer from scratch](../../../README.md) / [Detection, segmentation and tracking](../README.md)

# Object detection: finding objects and saying where they are

Knowing there is a car in the photo is not enough: how many, and where? You build a detector from scratch that divides the photo into cells, proposes boxes and removes the duplicates.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/24-object-detection/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/object-detection)

## Why you need it

A car park wants to know how many spaces are free. You already have a classifier: you show it the photo and it answers "car". Thanks, but how many? And in which spaces?

![One answer for the whole photo, or one for each object](figures/tasks.en.svg)

*A classifier answers just once. A detector answers once for each object.*

**Object detection** means finding all the objects in a photo and giving each one a rectangle, a class and a confidence. It underlies a great many products: counting people and goods, checking that workers wear a helmet, reading number plates, stopping a robot in front of an obstacle.

There is a new difficulty. A network has an output of fixed size, always the same numbers. Objects, on the other hand, can be zero, three or fifty. How do you answer with a list of variable length?

In this lesson you build the solution, one piece at a time. In about half a minute of training on your computer you will have a detector that finds 638 objects out of 652.

## How it works

### Measuring how much two boxes coincide

First of all we need a way to say whether a box is right. It will never be identical to the pixel, so we measure how much it overlaps the real one. This is **IoU** (*intersection over union*):

$$\text{IoU} = \frac{\text{shared area}}{\text{total area covered by the two}}$$

![White the real box, orange the guess, green the area they share](figures/overlap.en.svg)

*A shift of a quarter of the side is enough to fall to 0.6.*

It is 1 if they coincide and 0 if they do not touch. A sum by hand, for the first case: two 20 × 20 squares, one moved by 5. They share $15 \times 20 = 300$. In all they cover $400 + 400 - 300 = 500$. So $300 / 500 = 0.6$.

By habit a box with IoU above 0.5 is considered right. For a robot that has to grasp an object much more is asked.

### The grid

The idea that solves the variable length problem is to divide the photo into **cells**. Each cell always answers the same question: *is there an object here? Of which class? How far away are its four sides?*

![The grid: only the coloured cells must answer](figures/cells.en.svg)

*On the left the cells responsible for each object. On the right what one of them answers.*

With an 8 × 8 grid and two classes, each cell gives 6 numbers: 2 for the classes and 4 for the distances. The output is always $6 \times 8 \times 8$, whatever the number of objects. Where there is nothing, the cell says "nothing".

A convolutional network does this naturally. After three halvings, a 64 × 64 photo has become an 8 × 8 map, and each position of the map looks at its own area of the photo. All it takes is a last layer that produces 6 channels.

### Who answers for what

In training you must decide which cell is responsible for which object. It is called **assignment**. Here we use a simple rule: the cells near the centre answer. In modern detectors this choice is smarter (the cells already predicting best are assigned) and it is one of the things that most sets them apart.

### Learning the four sides

For the sides the answer is not a class but a number, so the loss measures distance. The simplest is the absolute difference between the predicted distance and the real one. It has a flaw: an error of 3 pixels weighs the same on an object 10 wide and on one 300 wide, but in the first case the box is useless and in the second it is perfect.

That is why many detectors use IoU itself as a loss, that is $1 - \text{IoU}$, which takes size into account. With one addition: if the two boxes do not touch, IoU is 0 anyway, whether they are near or far, and the network would not know which way to move. Variants such as **GIoU** add a term that says how far apart they are. You will write it in the exercise of the repo.

In the lesson we take the first road, because our objects have similar sizes.

### Almost everything is background

Out of 64 cells, on average fewer than 5 contain an object. The others are background, easy to recognise. Taken one by one they have a tiny loss, but there are a great many of them, and added up they drown out the few that matter. The network discovers that always saying "nothing" pays.

**Focal loss** changes the volume of each cell:

$$\text{focal} = (1 - p)^2 \cdot \bigl(-\log p\bigr)$$

$p$ is the probability given to the right answer, and $-\log p$ is the usual cross-entropy. The factor in front is almost 0 when the network is already right.

![Focal loss: the easy cells almost stop counting](figures/focal.en.svg)

*With p = 0.9 the factor is 0.01: that cell weighs a hundred times less.*

### The duplicates

Several neighbouring cells see the same object and propose almost equal boxes.

![Several neighbouring cells see the same object](figures/before-after.en.svg)

*Seven proposals for three objects.*

**NMS** (*non-maximum suppression*) cleans up:

1. take the box with the highest confidence and keep it;
2. remove those of the same class that overlap it a lot;
3. repeat with the ones left.

## Build it

### Step 1: IoU

The function compares all the boxes of one list with all those of another, in one go. `clamp(min=0)` is needed when the boxes do not touch: without it, two negative sides multiplied would give a made-up positive area.

```python
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

SIZE = 64
NAMES = ["box", "ball"]

def iou(a, b):
    """Boxes x1, y1, x2, y2: (n, 4) and (m, 4) -> (n, m) table of overlaps"""
    top_left = torch.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = (bottom_right - top_left).clamp(min=0).prod(-1)     # 0 if they do not touch
    area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return shared / (area(a)[:, None] + area(b)[None] - shared)

real = torch.tensor([[10., 10, 30, 30]])
guesses = torch.tensor([[10., 10, 30, 30], [15, 10, 35, 30], [20, 20, 40, 40], [40, 40, 60, 60]])
print("IoU:", [round(v, 2) for v in iou(real, guesses)[0].tolist()])
```
```text
IoU: [1.0, 0.6, 0.14, 0.0]
```

### Step 2: the photos

Scenes full of noise, with boxes and balls of random size and light. The annotations are exact, because we are the ones drawing.

```python
yy, xx = torch.meshgrid(torch.arange(SIZE) + 0.5, torch.arange(SIZE) + 0.5, indexing="ij")

def scene():
    """A noisy photo with one to four objects, their boxes and their classes"""
    img, boxes, classes = torch.randn(1, SIZE, SIZE) * 0.25, [], []
    for _ in range(torch.randint(1, 5, ()).item()):
        w = torch.randint(10, 25, ()).item()
        x, y = torch.randint(0, SIZE - w, (2,)).tolist()
        new = torch.tensor([[x, y, x + w, y + w]]).float()
        if boxes and iou(new, torch.cat(boxes)).max() > 0.1:     # not one on top of the other
            continue
        kind = torch.randint(0, 2, ()).item()
        inside = (xx > x) & (xx < x + w) & (yy > y) & (yy < y + w)
        if kind == 1:
            inside = (xx - x - w / 2) ** 2 + (yy - y - w / 2) ** 2 < (w / 2) ** 2
        img[0][inside] += 0.6 + 0.6 * torch.rand(())
        boxes.append(new); classes.append(kind)
    return img, torch.cat(boxes), torch.tensor(classes)

photos = [scene() for _ in range(2000)]
test = [scene() for _ in range(300)]
count = [len(b) for _, b, _ in photos]
print(f"{len(photos)} photos, from {min(count)} to {max(count)} objects each")
```
```text
2000 photos, from 1 to 4 objects each
```

### Step 3: the answers we want from each cell

`targets` turns the list of boxes into two tables. `what` tells each cell the right class, `where` the four distances, measured in cells, so the numbers stay small.

```python
GRID, CELL = 8, SIZE // 8                                        # 8 x 8 cells of 8 pixels
centre = (torch.arange(GRID) + 0.5) * CELL
cy, cx = torch.meshgrid(centre, centre, indexing="ij")

def targets(boxes, classes):
    """What each cell should answer: the class (or nothing) and the distance of the four sides"""
    what, where = torch.zeros(2, GRID, GRID), torch.zeros(4, GRID, GRID)
    for (x1, y1, x2, y2), k in zip(boxes.tolist(), classes.tolist()):
        mx, my, reach = (x1 + x2) / 2, (y1 + y2) / 2, max((x2 - x1) / 3, CELL / 2)
        mine = ((cx - mx).abs() <= reach) & ((cy - my).abs() <= reach)   # cells near the middle
        what[:, mine] = 0
        what[k, mine] = 1
        where[:, mine] = torch.stack([cx - x1, cy - y1, x2 - cx, y2 - cy])[:, mine] / CELL
    return what, where

X = torch.stack([p[0] for p in photos])
pairs = [targets(b, c) for _, b, c in photos]
WHAT, WHERE = (torch.stack(v) for v in zip(*pairs))
print("answers for one photo:", tuple(WHAT[0].shape), "and", tuple(WHERE[0].shape))
print(f"cells with an object: {WHAT.amax(1).mean():.1%}, all the others are background")
```
```text
answers for one photo: (2, 8, 8) and (4, 8, 8)
cells with an object: 7.0%, all the others are background
```

93% of the cells must answer "nothing".

### Step 4: the network and the training

Six convolutional layers. The initial bias of −3 makes each cell start from "probably nothing here" (a probability of about 5%), and training begins smoothly. The loss has two parts: the class, for all the cells, and the sides, **only where there is an object**.

```python
def step(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

net = nn.Sequential(step(1, 16, 2), step(16, 32, 2), step(32, 64, 2),    # 64 -> 32 -> 16 -> 8
                    step(64, 64), step(64, 64), nn.Conv2d(64, 6, 1))
nn.init.constant_(net[-1].bias[:2], -3.0)                        # start from "nothing here"
print("a photo becomes", tuple(net(X[:1]).shape))

def loss(out, what, where):
    p, there = out[:, :2].sigmoid(), what.amax(1) > 0
    miss = F.binary_cross_entropy_with_logits(out[:, :2], what, reduction="none")
    sure = torch.where(what > 0, p, 1 - p)                       # how right it already is
    focal = ((1 - sure) ** 2 * miss).sum() / there.sum()
    sides = F.smooth_l1_loss(out[:, 2:].movedim(1, -1)[there], where.movedim(1, -1)[there])
    return focal + 2 * sides

opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
plan = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=15 * 63)
for epoch in range(15):
    for i in torch.randperm(len(X)).split(32):
        value = loss(net(X[i]), WHAT[i], WHERE[i])
        opt.zero_grad(); value.backward(); opt.step(); plan.step()
    if epoch % 7 == 0: print(f"epoch {epoch:>2}: loss {value.item():.3f}")
```
```text
a photo becomes (1, 6, 8, 8)
epoch  0: loss 0.568
epoch  7: loss 0.027
epoch 14: loss 0.007
```

### Step 5: what the grid proposes

A test photo never seen. We turn the distances back into boxes and keep those with confidence above 0.4.

```python
@torch.no_grad()
def raw(img):
    """All the boxes the grid proposes, with their confidence and class"""
    out = net.eval()(img[None])[0]
    score, kind = out[:2].sigmoid().max(0)
    left, up, right, down = out[2:] * CELL
    boxes = torch.stack([cx - left, cy - up, cx + right, cy + down], -1)
    return boxes.view(-1, 4), score.view(-1), kind.view(-1)

img, real, kinds = test[6]
boxes, score, kind = raw(img)
sure = score > 0.4
print(f"{len(real)} objects in the photo, {sure.sum()} boxes proposed")
for b, s, k in zip(boxes[sure], score[sure], kind[sure]):
    print(f"  {NAMES[k]:<5}{s:.2f}", b.round().int().tolist())
```
```text
3 objects in the photo, 7 boxes proposed
  ball 0.99 [4, 9, 19, 24]
  ball 0.99 [23, 15, 43, 35]
  ball 1.00 [24, 15, 44, 34]
  ball 0.99 [24, 14, 45, 35]
  ball 1.00 [23, 14, 45, 36]
  box  0.99 [37, 40, 52, 55]
  box  0.90 [37, 40, 52, 55]
```

The classes are right and the boxes almost perfect, but the large ball appears four times.

### Step 6: removing the duplicates

```python
def nms(boxes, score, kind, limit=0.5):
    """Keep the most confident box, drop those of the same class that overlap it, repeat"""
    order, keep = score.argsort(descending=True), []
    while len(order):
        best, rest = order[0], order[1:]
        keep.append(best.item())
        same = (iou(boxes[best][None], boxes[rest])[0] > limit) & (kind[rest] == kind[best])
        order = rest[~same]
    return torch.tensor(keep, dtype=torch.long)

def detect(img, confidence=0.4):
    boxes, score, kind = raw(img)
    boxes, score, kind = (v[score > confidence] for v in (boxes, score, kind))
    k = nms(boxes, score, kind)
    return boxes[k], score[k], kind[k]

print("after NMS:", len(detect(img)[0]), "boxes")
print("real:     ", sorted(real.int().tolist()))
print("found:    ", sorted(detect(img)[0].round().int().tolist()))
```
```text
after NMS: 3 boxes
real:      [[4, 10, 18, 24], [24, 15, 44, 35], [37, 40, 52, 55]]
found:     [[4, 9, 19, 24], [23, 14, 45, 36], [37, 40, 52, 55]]
```

Three objects, three boxes, at most one pixel off.

### Step 7: choosing the threshold

We repeat on 300 photos with different thresholds. An object is found if there is a box of the right class with IoU above 0.5. A box with no object is a **false alarm**.

```python
def examine(confidence):
    found = total = false = 0
    for img, real, kinds in test:
        boxes, _, kind = detect(img, confidence)
        ok = (iou(real, boxes) > 0.5) & (kinds[:, None] == kind[None])
        total += len(real)
        found += ok.any(1).sum().item()                          # objects with a good box
        false += (~ok.any(0)).sum().item()                       # boxes with no object
    return found, total, false

for confidence in (0.05, 0.2, 0.4, 0.6, 0.8):
    found, total, false = examine(confidence)
    print(f"confidence {confidence:.2f}: found {found} of {total}, false alarms {false}")
```
```text
confidence 0.05: found 643 of 652, false alarms 313
confidence 0.20: found 642 of 652, false alarms 29
confidence 0.40: found 638 of 652, false alarms 22
confidence 0.60: found 629 of 652, false alarms 11
confidence 0.80: found 606 of 652, false alarms 6
```

![Raising the threshold removes the false alarms, and then the objects too](figures/threshold.en.svg)

*There is no threshold that is right in general.*

To count cars in a car park 0.4 is fine. If each alarm sends out a guard, 0.8 is better. If you are looking for a missing person with a drone, 0.2: fewer are lost, and someone will check. How to sum up the whole curve in one number is the subject of the next lesson.

Run it: `python learn.py run 24`.

## In production

### Objects of all sizes

Our grid has cells of 8 pixels. An object of 5 pixels gets lost in one, one of 300 covers too many. Real detectors use **several grids together**, taken from different points of the network.

![Fine cells for small objects, wide ones for large objects](figures/scales.en.svg)

*The information of the wide grids is carried back into the fine ones. It is called a feature pyramid.*

### Which models

| Family | Idea | Good to know |
|---|---|---|
| **YOLO** | A grid like ours, highly optimised | Very fast and well documented. The Ultralytics versions (YOLOv8, YOLO11, YOLO26) are licensed AGPL-3.0: for a closed-source product you need the paid one |
| **DETR** and relatives: RT-DETR, D-FINE, RF-DETR | A transformer with a fixed number of "questions", matched one to one with the objects | They do not need NMS. The code of these three is licensed Apache 2.0, but check the individual weights |
| **Faster R-CNN** | First looks for interesting areas, then classifies them | Slower, still common in research |

The distinction is blurring: YOLO26 can work without NMS too. Licences are as of December 2026, check them again before choosing.

### Using a ready-made one

```python
import torch
from PIL import Image
from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection

name = "PekingU/rtdetr_v2_r18vd"
processor = AutoImageProcessor.from_pretrained(name)
model = RTDetrV2ForObjectDetection.from_pretrained(name).eval()

photo = Image.open("car-park.jpg")
with torch.inference_mode():
    out = model(**processor(images=photo, return_tensors="pt"))
size = torch.tensor([(photo.height, photo.width)])                # height first
result = processor.post_process_object_detection(out, target_sizes=size, threshold=0.4)[0]
for box, score, label in zip(result["boxes"], result["scores"], result["labels"]):
    print(model.config.id2label[label.item()], round(score.item(), 2), box.round().tolist())
```

These models know the 80 classes of the COCO dataset: people, cars, chairs, dogs. For your own classes you do fine-tuning, often with a few hundred annotated photos, following what you saw in transfer learning.

### Fine-tuning, step by step

1. **Decide the classes and the annotation rules**, as in the lesson on data. Almost identical classes, such as "van" and "small van", double the work and the mistakes.
2. **Annotate 150-300 photos** taken from different situations, including some without objects.
3. **Put the test aside**, split by video or by place.
4. **Train** starting from ready-made weights, with mirroring, light changes and crops. Mosaic helps a lot, but it is usually switched off in the last epochs, so the model ends its training on normal photos.
5. **Look at the mistakes** and sort them: missed objects, imprecise boxes, swapped classes, false alarms. Each group has a different remedy.
6. **Add photos** for the largest group, and start again from step 4.

### The real time

The time a model declares is almost always that of the network alone, on a powerful GPU. Your program also has video decoding, resizing, moving the data to the GPU and NMS. Measure from the arrival of the photo to the list of boxes, on the device you will use. For a video at 25 frames per second you have 40 milliseconds in all, and you do not always need every frame: to count parked cars one every ten seconds is enough.

### Small objects

It is the most common problem. In order of effectiveness:

1. **more resolution**: an 8-pixel object does not have enough detail, whatever model you use;
2. **splitting the photo into tiles** that overlap, analysing them one by one and joining the results with a final NMS. It is needed for satellite photos and industrial parts;
3. **moving the camera closer**. It costs less than a month of training.

## Where it breaks

- **Confused box formats.** `x1, y1, x2, y2`, or corner and sides, or centre and sides divided by the photo. Before training draw the annotations on 20 photos.
- **Objects not annotated.** The model finds them, is punished, and learns to ignore them. It is one of the most frequent causes of missed objects.
- **No empty photos in training.** The model does not learn that sometimes there is nothing, and in production it sees objects everywhere.
- **NMS among crowded objects.** In a crowd two real people overlap a lot, and NMS removes one. Raise the limit, or use a model that does not need it.
- **Boxes on the reduced photo.** The model answers in the coordinates of the resized image. They must be brought back to the original, bands included, as in the first lesson.
- **The same threshold for all classes.** Rare classes often have lower confidences. Choose one per class, on the validation data.

## Key terms

| Term | What it means |
|---|---|
| Object detection | Finding the objects, with a box and a class for each |
| Bounding box | The rectangle around an object |
| IoU | The area two boxes share divided by the total area |
| Confidence | How sure the model is of a box |
| Cell | An area of the photo that answers on its own |
| Assignment | Deciding which cell is responsible for which object |
| Focal loss | A loss that gives little weight to cases already understood |
| NMS | Removing duplicate boxes, keeping the most confident |
| Feature pyramid | Several grids, fine and wide, for objects of different sizes |
| False alarm | A box where there is no object |

## Exercise: Boxes without format mix-ups

The same box can be written in different ways: two corners, a corner plus the sides, the center plus the sides in proportion to the photo. Confusing them is the most common mistake in object detection. Here you write a safe conversion and the two calculations you always need.

- **`convert`** goes from one format to another. *Hint: do not write a formula for each pair. Bring everything to `xyxy` (two corners) first, and from there to the requested format.*
- **`giou`** is an IoU that stays useful when the two boxes do not touch: it takes points away according to the empty space in the smallest rectangle containing both. *Hint: compute intersection and union as in the lesson; for the containing rectangle take the minimum of the top corners and the maximum of the bottom ones.*
- **`nms`** removes duplicates, but **only between boxes of the same class**: a dog in front of a person is not a duplicate. *Hint: visit the boxes from the most to the least confident, and compare each with those already kept.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 24
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A box goes from (0, 0) to (10, 10), another from (5, 5) to (15, 15). What is the IoU? *Hint: the shared area is 5 × 5.*
2. **Without focal loss.** Remove the factor `(1 - sure) ** 2` and compare the final table. Which column changes most? *Hint: also put the initial bias back to zero and look at the first epochs.*
3. **Crowded objects.** In `scene` allow overlaps up to 0.6 and try different `limit`s in NMS. Where do you lose objects, and where do duplicates appear? *Hint: use only balls, so the class does not help.*
4. **A third class.** Add a triangle. *Hint: change the output channels from 6 to 7 and every place where `:2` appears.*

**Done when** you have annotated 150 photos of an object of your choice, fine-tuned an already trained detector, it works on a video shot in a place that is not in the dataset, and you have sorted 20 mistakes by cause.

## Check your understanding

**1. Two boxes have an area of 100 each and share an area of 50. What is the IoU?**

- **A.** 0.5
- **B.** 0.33
- **C.** 0.25

<details>
<summary>Answer</summary>

**B.** The total area is 100 + 100 − 50 = 150, because the shared part is counted once. 50 / 150 = 0.33.

</details>

**2. Why can't a network answer directly with the list of boxes?**

- **A.** Because the list changes length from photo to photo, while the output of a network has a fixed size
- **B.** Because boxes are whole numbers
- **C.** Because it needs too much memory

<details>
<summary>Answer</summary>

**A.** That is why a grid is used: each cell always answers, if only to say "nothing here".

</details>

**3. What does NMS do?**

- **A.** It raises the confidence of the right boxes
- **B.** It moves the boxes towards the objects
- **C.** Among boxes that overlap a lot it keeps the most confident

<details>
<summary>Answer</summary>

**C.** Several neighbouring cells see the same object and propose almost the same box. NMS leaves one.

</details>

**4. 93% of the cells are background. What problem does this cause, and how is it fixed?**

- **A.** None, more data is always better
- **B.** The loss is dominated by easy cells; focal loss makes them weigh very little
- **C.** Training is slower; you add layers

<details>
<summary>Answer</summary>

**B.** It would pay the network to always say "nothing". Focal loss takes weight off what it has already understood.

</details>

**5. You lower the confidence threshold from 0.4 to 0.05. What do you expect?**

- **A.** A few more objects found and many more false alarms
- **B.** Fewer boxes
- **C.** More precise boxes

<details>
<summary>Answer</summary>

**A.** In the lesson you go from 638 to 643 objects found, but false alarms rise from 22 to 313.

</details>

## Go deeper

- [You Only Look Once](https://arxiv.org/abs/1506.02640)
- [End-to-End Object Detection with Transformers (DETR)](https://arxiv.org/abs/2005.12872)
- [RT-DETRv2 in Hugging Face Transformers](https://huggingface.co/docs/transformers/model_doc/rt_detr_v2)

---

[← 23. Data for computer vision: collecting, labelling, checking](../23-vision-data/README.md) &nbsp;·&nbsp; [25. Measuring a detector: AP, mAP and what they hide →](../25-detection-metrics/README.md)
