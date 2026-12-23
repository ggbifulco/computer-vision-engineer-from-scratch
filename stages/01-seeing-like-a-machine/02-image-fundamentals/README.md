[Computer Vision Engineer from scratch](../../../README.md) / [Seeing like a machine](../README.md)

# What an image is to a machine

Pixels, channels, colour spaces and resizing: the mistakes nobody sees.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/02-image-fundamentals/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-fundamentals)

## Why you need it

A network does not see a cat: it sees a grid of numbers. If those numbers arrive in a different order, scale or resolution from training, the model quietly gets worse. Many "mysterious" production problems start in the three lines that load the image.

## How it works

A colour image is an array `(height, width, 3)` of integers from 0 to 255. Mind four things:

- **Axis order**: PyTorch wants `(channels, height, width)`, image libraries use `(height, width, channels)`.
- **Colour order**: RGB almost everywhere, BGR in OpenCV.
- **Gamma**: stored values are not proportional to light. For physically correct averages and blurs go to linear space first.
- **Coordinates**: `x` is the column, `y` the row, so you index `img[y, x]`.

Colour spaces separate different information: HSV isolates hue, handy for picking coloured objects, LAB isolates lightness, handy for correcting illumination.

## Build it

Naive and correct resizing on a fine pattern, then the full preparation of a network input.

```python
import numpy as np

# Fine stripes, one pixel wide: their true average is mid grey
stripes = np.zeros((64, 64), np.float32); stripes[:, ::2] = 1.0

def subsample(img, k): return img[::k, ::k]                       # nearest neighbour
def area(img, k):                                                 # average every k x k block
    h, w = img.shape[0] // k * k, img.shape[1] // k * k
    return img[:h, :w].reshape(h // k, k, w // k, k, *img.shape[2:]).mean((1, 3))

print("true mean 0.50 | subsample:", subsample(stripes, 4).mean(), "| area:", area(stripes, 4).mean())

# Averaging black and white: gamma matters
to_linear = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
to_srgb = lambda l: np.where(l <= 0.0031308, l * 12.92, 1.055 * np.clip(l, 0, None) ** (1 / 2.4) - 0.055)
print("black+white averaged on stored values:", round(255 * 0.5), " in linear light:", int(255 * to_srgb((to_linear(0.0) + to_linear(1.0)) / 2)))

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])   # ImageNet statistics

def letterbox(img, size):
    """Resize keeping proportions, pad the rest. Returns what is needed to map boxes back."""
    h, w = img.shape[:2]; s = size / max(h, w)
    nh, nw = round(h * s), round(w * s)
    ys = np.clip((np.arange(nh) / s).astype(int), 0, h - 1); xs = np.clip((np.arange(nw) / s).astype(int), 0, w - 1)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = img[ys][:, xs]
    return out, (s, left, top)

def preprocess(bgr, size=224):
    rgb = bgr[..., ::-1]
    boxed, back = letterbox(rgb, size)
    x = (boxed.astype(np.float32) / 255 - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32), back      # (1, 3, H, W)

frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)
x, (s, left, top) = preprocess(frame)
print(x.shape, x.dtype, "range", x.min().round(1), x.max().round(1))
px, py = 320, 240                                                  # a point in the original frame
qx, qy = px * s + left, py * s + top
print("point maps to", (qx, qy), "and back to", ((qx - left) / s, (qy - top) / s))
```

Run it: `python learn.py run 2`. On a laptop CPU it prints (times will differ):

```text
true mean 0.50 | subsample: 1.0 | area: 0.5
black+white averaged on stored values: 128  in linear light: 187
(1, 3, 224, 224) float32 range -2.1 2.6
point maps to (112.0, 112.0) and back to (320.0, 240.00000000000003)
```

## In production

Write **one** preprocessing function and use it in training, evaluation and serving. When serving is in another language, save ten images with the expected tensor and compare them in an automated test. Read EXIF orientation: phone photos are often rotated in metadata, not in pixels. Use functions with antialiasing (`antialias=True` in torchvision, `INTER_AREA` in OpenCV) to shrink.

## Where it breaks

- **Stretching images.** Going from 1920×1080 to 640×640 without padding distorts every object.
- **Normalising twice**, once in the dataset and once in the model.
- **Stale annotations.** You resize the image and leave the boxes in the old coordinates.

## Exercise: Resize and map back, to the pixel

Two libraries can resize the same image and disagree by half a pixel: enough to lose accuracy after deployment. Write a bilinear resize with the pixel-centre convention, and the inverse letterbox that brings boxes back to the original frame.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 2
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Write a function that draws what the network really receives, turning the tensor back into an image with boxes on top. **Done when** you run it on 20 examples from a public dataset and find at least one anomaly in the data.

## Check your understanding

**1. The model does well in Python but badly in the app that reads with OpenCV. First suspect?**

- **A.** The model is too small
- **B.** Channels are in BGR order instead of RGB
- **C.** Not enough epochs

<details>
<summary>Answer</summary>

**B.** OpenCV loads BGR. Swapped red and blue raise nothing, only worse predictions.

</details>

**2. Why filter before shrinking?**

- **A.** To save memory
- **B.** To raise contrast
- **C.** To avoid aliasing: fine details turning into false patterns

<details>
<summary>Answer</summary>

**C.** Taking one pixel in four ignores everything in between.

</details>

## Go deeper

- [OpenCV: Changing Colorspaces](https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html)
- [On Aliased Resizing and Surprising Subtleties in GAN Evaluation](https://arxiv.org/abs/2104.11222)

---

[← 1. Thinking in vectors with NumPy](../01-numpy-vectors/README.md) &nbsp;·&nbsp; [3. Filters, edges and classical vision →](../03-image-filtering/README.md)
