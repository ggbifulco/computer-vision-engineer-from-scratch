[Computer Vision Engineer from scratch](../../../README.md) / [The basics of images](../README.md)

# Filters, edges and classical computer vision

Counting the pills on a belt and finding the broken one, without training anything. Blur, thresholds, morphology, connected components and edges: tools still used every day, even next to neural networks.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/04-image-filtering/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-filtering)

## Why you need it

In a factory, pills run along a dark belt. They have to be counted before they end up in the bottle, and the broken ones discarded. There is a camera above the belt, a cheap little computer and a few milliseconds for each photo.

The temptation is to train a neural network. But that would take thousands of photos with answers written by hand, and perhaps a graphics card. Here the situation is simple: still camera, constant light, light objects on a dark background. A few operations on the pixels are enough.

![From the noisy image to objects that can be counted](figures/stages.en.svg)

*Four steps, no training. One pill is broken and two are touching: we will deal with them.*

This is **classical computer vision**, the one that existed before networks. It is worth learning for three reasons:

- it still solves a great many problems in factories, laboratories and warehouses;
- it is used to prepare images for networks and to clean up their answers;
- the operation behind it all, the **filter**, is the same one convolutional networks use. The difference is that here you choose the numbers.

By the end you will have a program that counts, measures and reports defects, written from scratch.

## How it works

### The problem: noise

Every camera is a little wrong. Two pixels of the same pill should have the same value, but one reads 147 and the one next to it 220. These random variations are called **noise**, and they grow when there is little light.

If you try to separate light and dark by looking at one pixel at a time, noise ruins the result: some pixels of the belt look like a pill, some pixels of the pills look like belt.

The idea for defending yourself is simple. The errors are random: one goes up, one goes down. If you average with the neighbours, the errors largely cancel out, and what is left is the true value.

### The filter: an average that slides

![A filter: multiply the neighbours by the weights and add up](figures/kernel.en.svg)

*The pixel in the middle was worth 200 because of noise. The neighbours say 90.*

Take a square of 3 × 3 pixels, multiply each by a weight, add everything up. The result becomes the new value of the central pixel. Then you move the square by one pixel and start again, until you have covered the whole image.

$$\text{new}(y, x) = \sum_{i}\sum_{j} \; k(i, j)\cdot \text{old}(y + i,\; x + j)$$

$k$ is the little table of weights and is called a **kernel**, $i$ and $j$ run over its rows and columns. The two sums just mean "add up over all the pixels under the window".

Changing the weights changes the effect:

- **all equal to 1/9**: an average, which blurs and removes noise;
- **larger in the middle, smaller and smaller towards the sides**: a softer blur, the **Gaussian blur**. Its width is set by one number, $\sigma$ (sigma);
- **negative on one side and positive on the other**: a difference, which finds edges. We will get there shortly.

Blurring has a price: real outlines become less sharp too. The more noise you remove, the more detail you lose.

### The threshold: splitting into two groups

Count how many pixels there are for each level of brightness and draw the result. It is called a **histogram**.

![Blurring separates the two groups of brightness, and the threshold goes in between](figures/histogram.en.svg)

*Before the blur belt and pills are mixed up. Afterwards there are two separate mountains.*

After the blur the high mountain is the belt, the low one the pills. Just choose a number in the valley: above it is pill, below it is belt. That number is the **threshold**.

You can also let the program choose it. **Otsu's method** tries them all, from 0 to 255, and keeps the one that best separates the two groups. "Best" is measured like this:

$$\text{separation} = w_0 \cdot w_1 \cdot (\mu_1 - \mu_0)^2$$

- $w_0$ and $w_1$ are the shares of pixels below and above the threshold;
- $\mu_0$ and $\mu_1$ are the average brightnesses of the two groups.

The score is high when the two averages are far apart and neither group is almost empty. For example, with 80% of the pixels averaging 70 and 20% averaging 190: $0.8 \times 0.2 \times 120^2 = 2{,}304$.

### Cleaning the mask

The threshold produces a **mask**: true where there is a pill, false elsewhere. It usually has two flaws: extra specks and holes. They are corrected with two moves, together called **morphology**:

- **erosion**: a pixel stays true only if the whole little square around it is true. Objects get thinner and specks disappear;
- **dilation**: a pixel becomes true if at least one neighbour is true. Objects get wider and holes close.

On their own they change the size of the objects. In pairs they do not:

![Opening removes the specks, closing fills the holes](figures/morphology.en.svg)

*Opening: erosion and then dilation. Closing: dilation and then erosion.*

### From pixels to objects

A mask says which pixels are "pill", but not how many pills there are. To count them you use **connected components**. It works like the bucket of a drawing program: start from a true pixel, colour those touching it, then those touching these, until you find no more. You have finished one object. Look for a true pixel not yet coloured and start again with another colour.

Now each object is a list of pixels, and it can be measured: how many they are (the **area**), where the centre is, how round it is. For roundness we compare the area with that of the smallest circle containing it:

$$\text{roundness} = \frac{\text{area}}{\pi \, r^2}$$

where $r$ is the distance between the centre and the furthest pixel. A perfect circle is worth 1, half a pill much less.

### Objects that touch

Two pills stuck together become a single object. To separate them you look for their "hearts": the pixels far from the edge.

![Two touching pills are separated by looking for their centres](figures/hearts.en.svg)

*In the middle: the brighter the colour, the further the edge. Keeping only the deepest points leaves two groups.*

The table of distances from the edge is called the **distance transform**. Where the pills touch the shape is narrow, so the distance is small: that is where you can cut.

### Edges

What is an edge? A point where brightness changes suddenly. To find it a subtraction is enough: the pixel on the right minus the pixel on the left. If they are equal it makes zero. If one is 190 and the other 70 it makes 120.

The **Sobel** filter does just this, on three rows at once to resist noise a little:

$$S_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}$$

On a jump from 70 to 190 it gives $(1 + 2 + 1) \times (190 - 70) = 480$. The same filter, turned by 90 degrees, finds changes from top to bottom. If $g_x$ and $g_y$ are the two results, the strength of the edge is the hypotenuse of a triangle:

$$\text{strength} = \sqrt{g_x^2 + g_y^2}$$

![Where brightness changes suddenly there is an edge](figures/edge.en.svg)

*The Sobel filter on a real photo. Photo by danielbuechele, licence CC BY 2.0.*

With the edges alone you still recognise the building, even though colours and surfaces have gone. Remember this: when you look inside a convolutional network, in the first layers you will find filters very similar to these, which the network discovered by itself.

## Build it

### Step 1: the belt

We build the scene, so we know the right answer: 10 pills, one broken and two stuck together. `yy` and `xx` hold the row and the column of each pixel, and the equation of the circle decides which ones to colour. Then we add the noise.

```python
import numpy as np
rng = np.random.default_rng(3)

yy, xx = np.mgrid[:240, :360]
PILLS = [(50, 60, 22), (55, 150, 22), (48, 250, 22), (125, 75, 22), (120, 200, 22),
         (130, 243, 22), (195, 55, 22), (190, 150, 22), (185, 300, 22), (70, 320, 22)]
clean = np.full((240, 360), 70.0)                            # the belt is dark
for cy, cx, r in PILLS:
    clean[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = 190     # the pills are light
clean[172:240, 150:180] = 70                                 # one pill is broken

scene = np.clip(clean + rng.normal(0, 38, clean.shape), 0, 255)
print("pills on the belt:", len(PILLS), "| image", scene.shape)
print("a row inside a pill:", scene[50, 52:60].astype(int))
```
```text
pills on the belt: 10 | image (240, 360)
a row inside a pill: [239 207 147 220 171 199 219 181]
```

These eight pixels should all be worth 190. They go from 147 to 239.

### Step 2: the filter

`np.pad` adds a frame by repeating the pixels of the border, otherwise at the margins some neighbours would be missing. `sliding_window_view` prepares all the 3 × 3 windows without copying them, and `einsum` multiplies each by the kernel and adds up. It is the formula seen above, written in one line.

```python
def filter2d(img, kernel):
    """Slide the kernel over the image; at each position multiply and add"""
    h, w = kernel.shape
    padded = np.pad(img, ((h // 2, h // 2), (w // 2, w // 2)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (h, w))
    return np.einsum("ijkl,kl->ij", windows, kernel)

def gaussian(sigma):
    r = int(3 * sigma)
    g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
    return np.outer(g, g) / g.sum() ** 2

mean3 = np.full((3, 3), 1 / 9)
patch = np.array([[60, 80, 70], [90, 200, 60], [70, 80, 100.0]])
print("the 3 x 3 patch becomes", filter2d(patch, mean3)[1, 1])

belt = np.s_[80:100, 100:160]                                # a piece with no pills
for name, img in (("as it is", scene), ("mean 3 x 3", filter2d(scene, mean3)),
                  ("gaussian, sigma 2", filter2d(scene, gaussian(2)))):
    print(f"{name:<18} noise on the belt: {img[belt].std():5.1f}")
smooth = filter2d(scene, gaussian(2))
```
```text
the 3 x 3 patch becomes 90.0
as it is           noise on the belt:  39.0
mean 3 x 3         noise on the belt:  12.9
gaussian, sigma 2  noise on the belt:   5.3
```

Averaging 9 pixels cuts the noise by 3 times, from 39 to 13. It is no accident: when you average $n$ values with independent errors, the error is divided by $\sqrt{n}$. The Gaussian blur with $\sigma = 2$ looks at many more pixels and goes down to 5.

### Step 3: the automatic threshold

`share` is the histogram, `dark` the share of pixels up to that level. The formula inside `between` is that of the separation, rewritten to compute all 256 thresholds at once.

```python
def otsu(img):
    """The threshold that best separates two groups of brightness"""
    share = np.bincount(img.astype(int).ravel(), minlength=256) / img.size
    dark = share.cumsum()                                    # how many pixels are below
    total = (share * np.arange(256)).cumsum()
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (total[-1] * dark - total) ** 2 / (dark * (1 - dark))
    return int(np.nanargmax(between))

print("threshold:", otsu(smooth))
mask = smooth > otsu(smooth)
raw = scene > otsu(scene)
truth = clean > 130
print(f"wrong pixels without blur: {(raw != truth).mean():.1%}",
      f"| with blur: {(mask != truth).mean():.1%}")
```
```text
threshold: 125
wrong pixels without blur: 9.9% | with blur: 0.3%
```

Otsu chose 125, almost halfway between 70 and 190, without knowing anything about the scene. With the blur the wrong pixels go from 9.9% to 0.3%.

### Step 4: counting

`components` is the bucket. `todo` remembers which pixels are left, `stack` is the list of those to visit.

```python
def components(mask):
    """Groups of touching pixels, each as an array of (row, column)"""
    todo, groups = mask.copy(), []
    for start in zip(*np.nonzero(mask)):
        if not todo[start]:
            continue
        todo[start] = False
        stack, pixels = [start], []
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= q[0] < mask.shape[0] and 0 <= q[1] < mask.shape[1] and todo[q]:
                    todo[q] = False
                    stack.append(q)
        groups.append(np.array(pixels))
    return groups

print("objects without blur:", len(components(raw)), "| with blur:", len(components(mask)))
```
```text
objects without blur: 6239 | with blur: 9
```

Without the blur the program sees 6,239 objects: almost every speck of noise is counted. With the blur it sees 9. We put in 10: the one stuck to its neighbour is missing.

### Step 5: morphology

Here we use a blur that is too weak on purpose, and add a dark reflection on a pill. `shrink`, the erosion, is written in a clever way: shrinking the objects is like making the background grow.

```python
def grow(mask, r=1):
    square = np.lib.stride_tricks.sliding_window_view(np.pad(mask, r), (2 * r + 1, 2 * r + 1))
    return square.any((2, 3))

def shrink(mask, r=1):
    return ~grow(~mask, r)

def opening(mask, r=1): return grow(shrink(mask, r), r)      # removes small specks
def closing(mask, r=1): return shrink(grow(mask, r), r)      # fills small holes

light = filter2d(scene, gaussian(0.7))                       # a blur that is too weak on purpose
rough = light > otsu(light)
rough[46:49, 56:59] = False                                  # a dark reflection on one pill
for name, m in (("weak blur", rough), ("+ opening", opening(rough, 2)),
                ("+ closing", closing(opening(rough, 2), 2))):
    holes = len(components(~m)) - 1                          # dark areas inside the pills
    print(f"{name:<10} objects {len(components(m)):>3} | holes {holes:>3}")
tidy = closing(opening(rough, 2), 2)
```
```text
weak blur  objects  17 | holes   1
+ opening  objects   9 | holes   1
+ closing  objects   9 | holes   0
```

Opening removes the eight specks, closing the hole of the reflection.

### Step 6: measuring and judging

How do we know how big a normal pill is? We ask the data: the **median** of the areas, that is the value in the middle after sorting them. Even if one is broken and two are stuck together, the median does not let itself be moved.

```python
def describe(pixels):
    y, x = pixels.T
    centre = (x.mean().round(), y.mean().round())
    radius = np.hypot(x - centre[0], y - centre[1]).max()
    return centre, len(pixels), len(pixels) / (np.pi * radius ** 2)

typical = np.median([len(c) for c in components(tidy)])
for pixels in components(tidy):
    centre, area, round_ = describe(pixels)
    ratio = area / typical
    verdict = f"{ratio:.0f} touching?" if ratio > 1.1 else "broken?" if ratio < 0.9 else "ok"
    print(f"x {centre[0]:3.0f}, y {centre[1]:3.0f} | area {area:>4} | round {round_:.2f} {verdict}")
```
```text
x 250, y  48 | area 1513 | round 0.94 ok
x  60, y  50 | area 1516 | round 0.96 ok
x 150, y  55 | area 1504 | round 0.94 ok
x 320, y  70 | area 1510 | round 0.94 ok
x 221, y 125 | area 3063 | round 0.49 2 touching?
x  75, y 125 | area 1520 | round 0.94 ok
x 300, y 185 | area 1515 | round 0.94 ok
x 140, y 190 | area  733 | round 0.45 broken?
x  55, y 195 | area 1503 | round 0.93 ok
```

A whole pill has an area of about 1,510 pixels, close to $\pi \times 22^2 \approx 1{,}521$. The broken one has half. The object with double area and roundness 0.49 is two pills stuck together. Every verdict can be explained with a number: for those who check quality that is worth a lot.

### Step 7: separating those stuck together

`depth` counts how many erosions it takes before each pixel disappears. It is a rather rough distance from the edge, but it is enough.

```python
def depth(mask):
    """How many times you can shrink the mask before each pixel disappears"""
    out, m = np.zeros(mask.shape, int), mask
    while m.any():
        out += m
        m = shrink(m)
    return out

deep = depth(tidy)
hearts = components(deep > 0.6 * deep.max())
print("deepest point:", deep.max(), "| hearts:", len(hearts), "| pills:", len(PILLS))
```
```text
deepest point: 16 | hearts: 10 | pills: 10
```

Ten hearts, ten pills. We chose the value 0.6 ourselves: if it is too low the two stay joined, if it is too high the broken one, which is thinner, disappears.

### Step 8: edges

First Sobel on a perfect edge, to check the sum done by hand. Then on the pills, with the direction of the change.

```python
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
step = np.array([[70, 70, 190, 190]] * 3, float)
print("on a clean border:", filter2d(step, sobel_x)[1])

def edges(img):
    gx, gy = filter2d(img, sobel_x), filter2d(img, sobel_x.T)
    return np.hypot(gx, gy), np.degrees(np.arctan2(gy, gx))

strong, angle = edges(smooth)
print(f"strength: rim {strong[50, 38]:.0f}, inside {strong[50, 60]:.0f}, "
      f"belt {strong[90, 120]:.0f}")
print(f"direction: left rim {angle[50, 38]:.0f}, top rim {angle[28, 60]:.0f} degrees")
noisy = edges(scene)[0]
print(f"without blur: rim {noisy[50, 38]:.0f}, belt up to {noisy[belt].max():.0f}")
```
```text
on a clean border: [  0. 480. 480.   0.]
strength: rim 177, inside 25, belt 5
direction: left rim -3, top rim 91 degrees
without blur: rim 640, belt up to 459
```

The rim is much stronger than the inside and the belt. The angle says in which direction light increases: on the left side towards the right (about 0°), at the top downwards (about 90°, because $y$ grows going down).

Without the blur, however, the empty belt reaches 459 and the real rim 640: you can hardly tell them apart. Subtracting neighbouring pixels **amplifies noise**, so first you blur and then you look for edges.

### Step 9: the light changes

Last test. Someone opens a window to the right of the belt.

```python
sun = clean + np.linspace(-20, 130, 360)[None]               # light coming from the right
sun = filter2d(np.clip(sun + rng.normal(0, 20, sun.shape), 0, 255), gaussian(2))
fixed = sun > otsu(sun)

def box_mean(img, r):
    """Mean over a large square, using cumulative sums: the cost does not depend on r"""
    p = np.pad(img, r, mode="edge")
    s = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    k = 2 * r + 1
    return (s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]) / k ** 2

local = sun > box_mean(sun, 40) + 15
for name, m in (("one threshold", fixed), ("local threshold", local)):
    print(f"{name:<15} wrong pixels {(m != truth).mean():.1%}")
```
```text
one threshold   wrong pixels 31.7%
local threshold wrong pixels 0.8%
```

![With uneven light a single threshold is not enough](figures/light.en.svg)

*On the right the lit belt is lighter than the pills in the shade.*

With a single threshold one pixel in three is wrong. The **local threshold** compares each pixel with the average of the area around it, and asks "are you lighter than your neighbours?" instead of "are you lighter than 125?". The errors go below 1%.

`box_mean` computes that average with cumulative sums. That way the cost does not depend on the size of the area, a trick you will meet often.

Run it: `python learn.py run 4`.

## In production

### With OpenCV

Everything you wrote already exists in OpenCV, and much faster. This is the same chain, from the image to the measurements:

```python
import cv2

grey = cv2.imread("belt.png", cv2.IMREAD_GRAYSCALE)
smooth = cv2.GaussianBlur(grey, (0, 0), sigmaX=2)
_, mask = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
square = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, square)
n, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
for i in range(1, n):                                  # 0 is the background
    print(centres[i].round(), stats[i, cv2.CC_STAT_AREA])
```

For edges people almost always use **Canny**, which starts from Sobel and adds two ideas: it thins each edge down to one pixel, and keeps weak edges only if they are attached to a strong one. You call it with `cv2.Canny(smooth, 50, 150)`, where the two numbers are the thresholds for "weak" and "strong".

### Which tool for which problem

| Problem | Tool | In OpenCV |
|---|---|---|
| Fine noise everywhere | Gaussian blur | `GaussianBlur` |
| Isolated white or black pixels | **Median filter**: it takes the middle value instead of the average | `medianBlur` |
| Uneven light | Local threshold | `adaptiveThreshold` |
| Specks and holes | Opening and closing | `morphologyEx` |
| Objects that touch | Distance transform and **watershed** | `distanceTransform`, `watershed` |
| Lines and circles | **Hough transform** | `HoughLinesP`, `HoughCircles` |
| Blurred photos | Variance of the Laplacian | `Laplacian(img, cv2.CV_64F).var()` |

The last row is an excellent guard for any model. The **Laplacian** is a filter that reacts to fine detail: in a sharp photo its answers vary a lot, in a blurred one they are nearly all the same. If the number is too low ask for another photo, before giving a wrong answer.

### Light first, then code

Those who do this job in factories always repeat it: half an hour spent fixing the light is worth more than a week spent fixing the code. A diffused lamp, a sheet covering the belt, a background of a different colour from the objects. If the difference is clear in the photo, the program will be short and reliable.

### Rules or neural network?

| | Classical computer vision | Neural network |
|---|---|---|
| Examples with the answer | Almost none | From hundreds to thousands |
| Speed | A few milliseconds on a cheap computer | Often needs a GPU |
| When the scene changes | Has to be adjusted by hand | You add examples |
| Why it decided so | You read it in the numbers | Hard to explain |
| Where it works | Controlled scenes | Streets, homes, people |

They are often used together: a network finds the objects, morphology cleans up the mask and connected components measure them.

## Where it breaks

- **The threshold written by hand.** The one that works at midday no longer works at sunset. Use Otsu or a local threshold, and if you can control the light.
- **Otsu on an empty belt.** The method always splits into two groups, even when there is only one: with no pills it "finds" the noise. Check that the two averages are far enough apart.
- **Too much blur.** Edges widen, nearby objects merge and measurements change. Use the least that is enough.
- **Measurements in pixels.** If you move the camera by ten centimetres all the areas change. Use ratios, as we did with the median, or move to millimetres, which is the topic of the next lesson.
- **One more rule every week.** When you add the tenth exception, the problem is no longer suited to rules.

## Key terms

| Term | What it means |
|---|---|
| Noise | Random variations of the pixels, which were not in the scene |
| Filter, kernel | The window that slides over the image, and the table of its weights |
| Gaussian blur | An average that gives more weight to pixels near the centre |
| Histogram | How many pixels there are for each level of brightness |
| Threshold | The number separating light and dark |
| Otsu's method | Chooses the threshold that best separates the two groups |
| Erosion, dilation | Thinning or widening the objects of a mask |
| Opening, closing | The two pairs that remove specks or fill holes |
| Connected components | The groups of touching pixels, one per object |
| Distance transform | How far each pixel is from the edge |
| Sobel, Canny | Two ways of finding edges |

## Exercise: Clean a mask and measure an object

After the threshold there are specks to remove and holes to fill. Write the tools to do it, then get numbers out of the clean mask.

- **`erode`** and **`dilate`** make things thinner and wider. *Hint: with `sliding_window_view` you look at the square around each pixel; `all` for erosion, `any` for dilation.*
- **`opening`** removes the specks. *Hint: first erosion, then dilation.*
- **`closing`** fills the holes. *Hint: add a frame of width `r` before starting and take it off at the end, otherwise objects on the border get eaten.*
- **`measure`** describes the object: area, box, centre and how much of the box it fills. *Hint: `np.nonzero` returns the rows first, then the columns.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 4
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Apply $S_x$ to three equal rows $[50, 50, 80]$, then to $[50, 80, 110]$. Which edge is stronger, and why? *Hint: the central pixel has weight zero.*
2. **More noise.** Raise the noise from 38 to 70 and look for the value of `sigma` that still gives 10 hearts. *Hint: try from 1 to 5 and look at the wrong pixels too.*
3. **Grains of salt.** Set 5% of the pixels to 255 at random, then compare the Gaussian blur with a 3 × 3 median filter. *Hint: `np.median(windows, axis=(2, 3))`.*
4. **The empty belt.** Remove all the pills and look at what the program counts. Add a check that answers "zero". *Hint: compare the distance between the two averages with the noise.*

**Done when** you photograph some coins on a sheet, your program computes the right total value in 9 photos out of 10 taken in different light, and you have written down under which conditions it stops working.

## Check your understanding

**1. Fixed camera, controlled light, dark parts on a light belt. Where do you start?**

- **A.** From a threshold and connected components
- **B.** From a neural network trained on thousands of photos
- **C.** From a multimodal model

<details>
<summary>Answer</summary>

**A.** No labels needed, it runs in a few milliseconds and, if it is wrong, you can see at which step.

</details>

**2. Why apply a blur before the threshold?**

- **A.** To make the image smaller
- **B.** Because noise pushes many pixels to the wrong side of the threshold, and averaging reduces it
- **C.** To make the edges sharper

<details>
<summary>Answer</summary>

**B.** In the example, the objects found go from over six thousand to nine.

</details>

**3. The mask has isolated specks on the background. Which operation removes them without shrinking the objects?**

- **A.** Erosion alone
- **B.** Closing
- **C.** Opening: erosion and then dilation

<details>
<summary>Answer</summary>

**C.** Erosion deletes the specks but thins everything. Dilation gives the objects their size back.

</details>

**4. A Sobel filter gives zero at a point. What does it mean?**

- **A.** That the pixel is black
- **B.** That brightness is the same on the left and on the right
- **C.** That there is a very strong edge

<details>
<summary>Answer</summary>

**B.** Sobel computes a difference. Where nothing changes the difference is zero, whether the area is light or dark.

</details>

**5. After a few months the system has 14 thresholds and each new product needs one more. What do you do?**

- **A.** Add the fifteenth
- **B.** Collect examples and try a model that learns: the rules have reached their limit
- **C.** Remove the blur

<details>
<summary>Answer</summary>

**B.** Rules are fine as long as the scene is under control. When variety grows, it is better to learn from examples.

</details>

## Go deeper

- [Szeliski: Computer Vision, Algorithms and Applications (free book)](https://szeliski.org/Book/)
- [OpenCV: Image Processing tutorials](https://docs.opencv.org/4.x/d2/d96/tutorial_py_table_of_contents_imgproc.html)
- [First Principles of Computer Vision](https://fpcv.cs.columbia.edu/)

---

[← 3. How a machine sees an image](../03-image-fundamentals/README.md) &nbsp;·&nbsp; [5. Camera geometry: from pixels to metres →](../05-camera-geometry/README.md)
