[Computer Vision Engineer from scratch](../../../README.md) / [Seeing like a machine](../README.md)

# Filters, edges and classical vision

Solving a problem without neural networks, when you can.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/03-image-filtering/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-filtering)

## Why you need it

Not everything needs a network. Counting pills, reading a gauge, finding a scratch on polished metal: with controlled light a few pixel operations suffice. And even when you use a network, classical vision prepares its inputs and tidies its outputs.

## How it works

A **filter** slides a small matrix over the image and computes a weighted sum at each position. The weights decide the effect: all equal blurs, bell-shaped (Gaussian) blurs gracefully, positive on one side and negative on the other finds **edges**. It is the same operation as in convolutional networks, with weights chosen by you instead of learnt.

A typical classical chain: blur → **threshold** → clean with **morphological** operations → separate **connected components** → measure. Otsu's method picks the threshold itself, looking for the one that best separates the two brightness groups.

## Build it

We count objects in a noisy image from scratch: blur, Otsu, connected components, measurement. Then an edge filter.

```python
import numpy as np
rng = np.random.default_rng(0)

yy, xx = np.mgrid[:120, :160]
img = np.full((120, 160), 200.0)                                       # bright belt
parts = [(30, 30, 10), (30, 90, 14), (80, 50, 12), (85, 120, 18), (25, 140, 9)]
for cy, cx, r in parts: img[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = 90
img = np.clip(img + rng.normal(0, 40, img.shape), 0, 255)              # heavy sensor noise

def filter2d(img, k):
    h, w = k.shape; p = np.pad(img, ((h // 2,) * 2, (w // 2,) * 2), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(p, (h, w))
    return np.einsum("ijkl,kl->ij", win, k)

def gaussian(sigma):
    r = int(3 * sigma); g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2)); g /= g.sum()
    return np.outer(g, g)

def otsu(img):
    hist = np.bincount(img.astype(int).ravel(), minlength=256) / img.size
    w = hist.cumsum(); m = (hist * np.arange(256)).cumsum()
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w - m) ** 2 / (w * (1 - w))                 # variance between the two groups
    return int(np.nanargmax(between))

def components(mask, min_area=0):
    seen, out = np.zeros_like(mask), []
    for start in zip(*np.nonzero(mask)):
        if seen[start]: continue
        stack, px = [start], []; seen[start] = True
        while stack:
            y, x = stack.pop(); px.append((y, x))
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= q[0] < mask.shape[0] and 0 <= q[1] < mask.shape[1] and mask[q] and not seen[q]:
                    seen[q] = True; stack.append(q)
        if len(px) >= min_area: out.append(np.array(px))
    return out

raw = components(img < otsu(img))
smooth = filter2d(img, gaussian(2.0))
blobs = components(smooth < otsu(smooth), min_area=50)
print(f"without blur: {len(raw)} objects; with blur and minimum area: {len(blobs)}; truth: {len(parts)}")
for b in sorted(blobs, key=len):
    print(f"  centre {b.mean(0).round()}, radius from area {np.sqrt(len(b) / np.pi):.1f}")

sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
gx, gy = filter2d(smooth, sobel_x), filter2d(smooth, sobel_x.T)
edge = np.hypot(gx, gy)
print("edge strength on the rim / inside:", edge[80, 38].round(), "/", edge[80, 50].round())
```

Run it: `python learn.py run 3`. On a laptop CPU it prints (times will differ):

```text
without blur: 1966 objects; with blur and minimum area: 5; truth: 5
  centre [ 25. 140.], radius from area 8.8
  centre [30. 30.], radius from area 9.7
  centre [80. 50.], radius from area 11.6
  centre [30. 90.], radius from area 14.0
  centre [ 85. 120.], radius from area 17.9
edge strength on the rim / inside: 182.0 / 14.0
```

## In production

OpenCV offers all this optimised: `GaussianBlur`, `threshold`, `morphologyEx`, `connectedComponentsWithStats`. Before writing code, improve the scene: diffuse light and a uniform background are worth a thousand lines. Use classical vision as a quality check too: the variance of the Laplacian catches blurry photos before they reach the model.

## Where it breaks

- **Fixed threshold with changing light.** The same threshold fails at sunset. Use adaptive thresholds or control the light.
- **Touching objects** become one. You need watershed, or a segmentation model.
- **Ten-parameter chains.** When each new case needs one more rule, it is time to move to a model.

## Exercise: Clean a mask with morphology

After a threshold you have specks to delete and holes to fill. Two operations, erosion and dilation, combine into the tools that do it. Then measure each object, so the mask becomes numbers someone can use.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 3
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Photograph coins on a sheet of paper and compute their total value using only classical vision. **Done when** it is right on 9 of 10 photos under different lighting, and you have listed the conditions in which it stops working.

## Check your understanding

**1. Fixed camera, controlled light, dark parts on a light belt. Where do you start?**

- **A.** Threshold and connected components
- **B.** A segmentation model to train
- **C.** A multimodal model

<details>
<summary>Answer</summary>

**A.** It runs in microseconds, needs no labels and is easy to explain.

</details>

**2. Why blur before looking for edges?**

- **A.** To make the image smaller
- **B.** Because the derivative amplifies noise
- **C.** To raise saturation

<details>
<summary>Answer</summary>

**B.** One odd pixel produces a huge variation.

</details>

## Go deeper

- [Szeliski: Computer Vision, Algorithms and Applications (free book)](https://szeliski.org/Book/)
- [OpenCV: Image Processing tutorials](https://docs.opencv.org/4.x/d2/d96/tutorial_py_table_of_contents_imgproc.html)

---

[← 2. What an image is to a machine](../02-image-fundamentals/README.md) &nbsp;·&nbsp; [4. Camera geometry →](../04-camera-geometry/README.md)
