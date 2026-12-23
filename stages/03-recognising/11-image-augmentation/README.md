[Computer Vision Engineer from scratch](../../../README.md) / [Recognising](../README.md)

# Data augmentation that reflects reality

Geometric and photometric transforms, with labels that follow them.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/11-image-augmentation/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-augmentation)

## Why you need it

You have 800 photos taken at noon. In production they will arrive at dusk, tilted and blurred. Augmentation teaches the model what does **not** matter, and usually costs less than any data collection. But if it invents impossible situations it teaches the wrong things.

## How it works

Two families:

- **Geometric**: crop, flip, rotation, scale. They move pixels, so they must move boxes, masks and keypoints too.
- **Photometric**: brightness, contrast, blur, compression. Annotations stay valid.

Then there are those that mix examples: **mixup** blends two images and their labels, **CutMix** pastes a piece of one onto the other, **mosaic** joins four and is common in detectors.

The criterion is a single question: *would an expert still give the same label, and could this image really arrive?*

## Build it

A small library where image and boxes travel together, with a check that boxes stay on the object.

```python
import numpy as np
rng = np.random.default_rng(0)

def hflip(img, boxes, p=0.5):                               # boxes: x1, y1, x2, y2
    if rng.random() > p: return img, boxes
    w = img.shape[1]; b = boxes.copy()
    b[:, [0, 2]] = w - boxes[:, [2, 0]]                     # swap: the left edge becomes the right one
    return img[:, ::-1], b

def random_crop(img, boxes, scale=(0.6, 1.0), min_visible=0.3):
    h, w = img.shape[:2]; s = rng.uniform(*scale)
    ch, cw = int(h * s), int(w * s)
    y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    b = boxes - [x0, y0, x0, y0]
    clipped = np.clip(b, 0, [cw, ch, cw, ch])
    area = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
    keep = area(clipped) / area(boxes) >= min_visible       # a sliver of an object is not an example
    return img[y0:y0 + ch, x0:x0 + cw], clipped[keep]

def photometric(img, boxes, strength=0.3):
    gain, bias = 1 + rng.uniform(-strength, strength), rng.uniform(-strength, strength) * 80
    noisy = img.astype(np.float32) * gain + bias + rng.normal(0, 6, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8), boxes   # clip BEFORE going back to uint8

def compose(*fs):
    def run(img, boxes):
        for f in fs: img, boxes = f(img, boxes)
        return img, boxes
    return run

def scene():
    img = np.full((100, 150, 3), 60, np.uint8); box = np.array([[20, 30, 60, 55]])
    img[30:55, 20:60] = 200
    return img, box

def alignment(img, boxes):                                  # is the object really inside its box?
    bright = img.mean(-1) > 110; x1, y1, x2, y2 = boxes[0].astype(int)
    return bright[y1:y2, x1:x2].mean()

aug = compose(hflip, random_crop, photometric)
scores, lost = [], 0
for _ in range(300):
    img, boxes = aug(*scene())
    if len(boxes) == 0: lost += 1
    else: scores.append(alignment(img, boxes))
print(f"object fills its box: {np.mean(scores):.1%} on average, minimum {min(scores):.1%}; dropped {lost} of 300")

img, box = scene()                                          # the classic bug: flip pixels, forget the box
print(f"flipped image with the old box: {alignment(img[:, ::-1], box):.1%}")
```

Run it: `python learn.py run 11`. On a laptop CPU it prints (times will differ):

```text
object fills its box: 100.0% on average, minimum 99.9%; dropped 9 of 300
flipped image with the old box: 0.0%
```

## In production

Use Albumentations or `torchvision.transforms.v2`, which transform images, boxes and masks together. Start with flip, crop and mild colour, then add only what imitates defects seen in production. Always look at a grid of 50 transformed images: if you struggle, you overdid it. For rare classes targeted collection beats augmentation.

## Where it breaks

- **The same seed in every loading process.** All workers produce identical variations.
- **Colour is the label.** If you classify fruit ripeness, shifting hue changes the answer.
- **Offline augmentation before splitting.** Variants of one photo end up in both training and test.

## Exercise: Labels that follow the pixels

Rotating an image takes one line; rotating its boxes is where bugs hide. Then implement CutMix, whose label depends on how much area was really pasted, not on the number you drew at random.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 11
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Take a classifier and a "hard" test set you built: dark, blurred, rotated. **Done when** a table shows which transform helps which condition and what it costs on normal images.

## Check your understanding

**1. You classify road signs. Which transform is dangerous?**

- **A.** Slight brightness change
- **B.** Mild noise
- **C.** Horizontal flip

<details>
<summary>Answer</summary>

**C.** 'Turn right' becomes 'turn left' while the label stays the same.

</details>

**2. When is random augmentation applied?**

- **A.** In training only, before normalisation
- **B.** In validation too
- **C.** Only in production

<details>
<summary>Answer</summary>

**A.** Validation must measure the model on the same real images every time.

</details>

## Go deeper

- [Albumentations documentation](https://albumentations.ai/docs/)
- [torchvision transforms v2](https://docs.pytorch.org/vision/stable/transforms.html)
- [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412)

---

[← 10. ResNet: how to go deep](../10-resnet/README.md) &nbsp;·&nbsp; [12. Transfer learning with little data →](../12-transfer-learning/README.md)
