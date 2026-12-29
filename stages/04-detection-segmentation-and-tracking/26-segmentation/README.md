[Computer Vision Engineer from scratch](../../../README.md) / [Detection, segmentation and tracking](../README.md)

# Segmentation: an answer for every pixel

A box around a crack does not say how long it is. You build a U-Net that follows it pixel by pixel, measure it with Dice and turn the mask into lengths, areas and counts.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 160 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/26-segmentation/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/segmentation)

## Why you need it

A drone photographs a bridge and the detector finds a crack: here is the box. Good. But those in charge of maintenance ask: how long is it? How wide? Has it grown in the last six months?

The box cannot answer. A thin diagonal crack fills perhaps 3% of its rectangle. We need to know **which pixels** are crack and which are not.

**Segmentation** does this: it gives an answer for every pixel. It is needed whenever you have to measure an area, follow an outline or cut out an object: the volume of a tumour, the surface of a farmed field, the blurred background in a video call, the free road in front of a car.

In this lesson you build a **U-Net**, the most used network for this job. You train it on thin cracks in the middle of noise and in the end you get what really matters: a length, with a typical error of 2.6%.

## How it works

### Three kinds of answer

![The same photo, three kinds of answer](figures/kinds.en.svg)

*Three cells and a speck of dust. Look at the two cells that touch.*

- **Semantic**: each pixel receives a class. The two attached cells become a single blue blob.
- **Instance**: each object has its own mask, so they can be counted.
- **Panoptic**: both things, on the whole photo.

To measure the surface of a meadow the first is enough. To count the cows you need the second.

### Measuring a mask

Accuracy, that is the percentage of right pixels, is misleading here.

![Accuracy says the two answers are equal. Dice does not](figures/trap.en.svg)

*Green the right pixels, red the wrong or missed ones.*

An answer that is almost good and one that saw nothing get the same 84%, because the background dominates. We need measures that look only at the overlap:

$$\text{Dice} = \frac{2 \times \text{shared pixels}}{\text{real pixels} + \text{given pixels}} \qquad \text{IoU} = \frac{\text{shared pixels}}{\text{all pixels covered}}$$

![Two ways of measuring the same overlap](figures/dice.en.svg)

*If a mask improves, both improve. Dice is always a little higher.*

The sum for the shifted answer: the crack has 16 pixels, the answer 16, they share 8. Dice is $2 \times 8 / 32 = 0.5$. IoU is $8 / 24 = 0.33$.

### Knowing what and knowing where

To understand that a line is a crack and not a scratch on the lens you have to look around, so you need a wide receptive field. You get it by reducing the image. But if you reduce it four times, a crack 2 pixels wide disappears.

**U-Net** solves the conflict with a U shape:

![U-Net: down to understand, up again to be precise](figures/unet.en.svg)

*The dashed lines are the bridges between the two sides.*

1. The **encoder** goes down: the map shrinks and the channels increase. At the bottom it knows what is there, roughly.
2. The **decoder** comes back up, enlarging the map to the starting size.
3. The **skip connections** copy the encoder's maps, still detailed, next to the decoder's maps of the same size. The decoder knows what to look for and the bridges tell it where the edge runs.

They are relatives of the ResNet shortcuts, with one difference: there you **add**, here you **place side by side**, that is the channels double.

### Enlarging a map

The decoder must double the size of a map, that is invent three new pixels for each one it has. There are two roads:

- **interpolating**, as when you enlarge a photo, and then applying a convolution that tidies up the result;
- using a **transposed convolution**, which learns on its own how to spread each value over its neighbours.

The second looks more powerful, but it has a known flaw: if the filters overlap unevenly, a kind of **checkerboard** appears in the mask. We use the first, which is simpler and does not have this problem.

### The loss

Each pixel is a small classification, so we start from cross-entropy. Its limit is the same as that of accuracy: with very few crack pixels, saying "nothing" costs little. Often **Dice loss** is added, that is $1 - \text{Dice}$, computed on the probabilities. It looks at the overlap, and does not care how much background there is.

## Build it

### Step 1: Dice and IoU

The three drawings above, with a crack of 16 pixels in a 10 × 10 image.

```python
import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

def overlap(guess, real):
    """Dice and IoU of two masks made of 0 and 1"""
    both = (guess * real).sum()
    return 2 * both / (guess.sum() + real.sum()), both / torch.maximum(guess, real).sum()

real = torch.zeros(10, 10); real[4:6, 1:9] = 1                   # a crack of 16 pixels
shifted = torch.zeros(10, 10); shifted[5:7, 1:9] = 1             # the right shape, one row lower
nothing = torch.zeros(10, 10)
for name, m in (("shifted by a row", shifted), ("nothing at all", nothing)):
    dice, iou = overlap(m, real)
    print(f"{name:<17} accuracy {(m == real).float().mean():.0%} | Dice {dice:.2f} | IoU {iou:.2f}")
```
```text
shifted by a row  accuracy 84% | Dice 0.50 | IoU 0.33
nothing at all    accuracy 84% | Dice 0.00 | IoU 0.00
```

### Step 2: walls with cracks

Each crack is a line 2 pixels thick that walks from left to right going up and down at random, almost drowned by noise. The mask marks exactly its pixels.

```python
SIZE = 64
def photos(n):
    """Noisy walls with a thin, wandering crack, and the mask that marks it"""
    x, mask = torch.randn(n, 1, SIZE, SIZE) * 0.5, torch.zeros(n, 1, SIZE, SIZE)
    for i in range(n):
        row = torch.randint(8, SIZE - 8, ()).item()
        for c in range(torch.randint(0, 20, ()).item(), torch.randint(40, SIZE, ()).item()):
            mask[i, 0, row:row + 2, c] = 1                       # two pixels thick
            row = min(max(row + torch.randint(-1, 2, ()).item(), 0), SIZE - 2)
    return x + 1.1 * mask, mask

X, M = photos(400)
Xt, Mt = photos(100)
print(f"cracks cover {M.mean():.1%} of the pixels")
print(f"answering 'no crack' everywhere: accuracy {1 - Mt.mean():.1%}, Dice 0")
```
```text
cracks cover 2.1% of the pixels
answering 'no crack' everywhere: accuracy 98.0%, Dice 0
```

### Step 3: the U-Net

Read `forward` following the drawing. `a` and `b` are the maps on the way down, `h` the bottom. Then `grow` doubles the size, a 1 × 1 layer reduces the channels, and `join` places side by side the map coming from the bridge. With `bridges=False` the bridges disappear, so we can measure what they are worth.

```python
def two(a, b):
    layer = lambda i, o: [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
    return nn.Sequential(*layer(a, b), *layer(b, b))

class UNet(nn.Module):
    def __init__(self, c=12, bridges=True):
        super().__init__()
        self.bridges, k = bridges, 2 if bridges else 1
        self.down1, self.down2, self.bottom = two(1, c), two(c, 2 * c), two(2 * c, 4 * c)
        self.less2, self.less1 = nn.Conv2d(4 * c, 2 * c, 1), nn.Conv2d(2 * c, c, 1)
        self.up2, self.up1 = two(k * 2 * c, 2 * c), two(k * c, c)
        self.last = nn.Conv2d(c, 1, 1)                           # one number per pixel

    def forward(self, x, show=False):
        a = self.down1(x)                                        # full size, fine details
        b = self.down2(F.max_pool2d(a, 2))                       # half
        h = self.bottom(F.max_pool2d(b, 2))                      # a quarter: sees far
        if show: print("going down:", *(tuple(t.shape[1:]) for t in (a, b, h)))
        grow = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear")
        join = lambda t, old: torch.cat([t, old], 1) if self.bridges else t
        h = self.up2(join(self.less2(grow(h)), b))
        h = self.up1(join(self.less1(grow(h)), a))
        if show: print("coming up: ", tuple(h.shape[1:]))
        return self.last(h)

print("answer:    ", tuple(UNet()(X[:1], show=True).shape[1:]))
```
```text
going down: (12, 64, 64) (24, 32, 32) (48, 16, 16)
coming up:  (12, 64, 64)
answer:     (1, 64, 64)
```

A 64 × 64 photo goes in, one number per pixel comes out.

### Step 4: do the bridges help?

Three identical trainings: without bridges, with bridges, and with bridges but without Dice loss.

```python
def dice_loss(out, mask):
    p, axes = out.sigmoid(), (1, 2, 3)
    return 1 - ((2 * (p * mask).sum(axes) + 1) / (p.sum(axes) + mask.sum(axes) + 1)).mean()

def train(bridges=True, dice=True, epochs=5):
    torch.manual_seed(1)
    net = UNet(bridges=bridges)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(16):
            out = net(X[i])
            loss = F.binary_cross_entropy_with_logits(out, M[i])
            if dice: loss = loss + dice_loss(out, M[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def masks(net, x=Xt): return (net(x) > 0).float()                # above 50% it is crack

nets = {"without bridges": train(bridges=False), "with bridges": train(),
        "no Dice loss": train(dice=False)}
for name, net in nets.items():
    dice, iou = overlap(masks(net), Mt)
    print(f"{name:<16} Dice {dice:.3f} | IoU {iou:.3f}")
```
```text
without bridges  Dice 0.765 | IoU 0.620
with bridges     Dice 0.927 | IoU 0.865
no Dice loss     Dice 0.939 | IoU 0.885
```

![The bridges give back the thin edges](figures/results.en.svg)

*Without bridges the crack is there, but swollen and rough.*

The bridges take Dice from 0.77 to 0.93. And the Dice loss? **Here it did not help**: without it, the result is even slightly better. It is a useful lesson: advice you find everywhere may not hold for your data, and two trainings are enough to find out.

### Step 5: when Dice loss helps

Then why does it exist? Let us look at what each wrong answer costs.

```python
nothing = torch.full_like(Mt, -4.0)                              # "crack: 2%" for every pixel
half = torch.where(Mt * (torch.arange(SIZE) < 32) > 0, 4.0, -4.0)   # sure, but only on the left
for name, out in (("nothing anywhere", nothing), ("half of the crack", half)):
    ce = F.binary_cross_entropy_with_logits(out, Mt)
    print(f"{name:<18} cross-entropy {ce:.2f} | Dice loss {dice_loss(out, Mt):.2f}")
```
```text
nothing anywhere   cross-entropy 0.10 | Dice loss 0.97
half of the crack  cross-entropy 0.06 | Dice loss 0.55
```

For cross-entropy finding nothing costs 0.10, a minor error. For Dice loss it costs 0.97, almost the maximum. With cracks at 2% the network manages anyway. With a lesion covering 0.1% of an X-ray it risks settling for the convenient answer, and there the second term makes the difference.

### Step 6: from the mask to the measure

Those who repair the bridge do not care about Dice. They want the length.

```python
found = masks(nets["with bridges"])
length = lambda m: m.amax(2).sum(-1)[:, 0]                       # columns touched by the crack
off = (length(found) - length(Mt)).abs() / length(Mt)
print(f"length: on average {length(Mt).mean():.0f} pixels, typical error {off.median():.1%}")
```
```text
length: on average 42 pixels, typical error 2.6%
```

If you know how many millimetres a pixel is worth, the final multiplication is easy. You saw how to get that number in the lesson on camera geometry.

### Step 7: counting objects that touch

`ndimage.label` groups the pixels connected to each other. With two attached cells it miscounts.

```python
yy, xx = np.mgrid[:60, :90]
cells = [(22, 20, 13), (22, 42, 13), (40, 72, 11)]               # row, column, radius
together = np.any([(yy - r) ** 2 + (xx - c) ** 2 < q ** 2 for r, c, q in cells], 0)
print("groups of connected pixels:", ndimage.label(together)[1])

depth = ndimage.distance_transform_edt(together)                 # distance from the nearest edge
cores, n = ndimage.label(depth > 0.7 * depth.max())
print("cores far from the edge:   ", n)
nearest = ndimage.distance_transform_edt(cores == 0, return_indices=True)[1]
separate = cores[tuple(nearest)] * together                      # each pixel to its nearest core
print("pixels per cell:", np.bincount(separate.ravel())[1:].tolist())
```
```text
groups of connected pixels: 2
cores far from the edge:    3
pixels per cell: [508, 495, 373]
```

![Two touching cells look like one: the cores tell them apart](figures/touching.en.svg)

*The narrow link between the two cells is close to the edge, the centres are not.*

The trick: for each pixel compute how far it is from the edge. The innermost points form a **core** for each cell. Once the cores are counted, each pixel goes to the nearest one. It is the simple version of a classic algorithm, *watershed*, and works well with roundish objects.

Run it: `python learn.py run 26`.

## In production

### Which tool for which job

| Situation | Where to start |
|---|---|
| Cracks, stains, land, vegetation | U-Net with an already trained encoder, for example with `segmentation_models_pytorch` |
| X-rays, CT scans, microscopy | **nnU-Net**: it configures itself from the data, and is a hard reference to beat |
| Objects to count or cut out | A detector that also gives masks: Mask R-CNN, YOLO and RF-DETR in their *seg* versions |
| Any object, without training | **SAM** |

### SAM: cutting out everything

**Segment Anything** is a family of models by Meta. You give it a click or a box and it returns the mask of the object, even if it has never seen that category. Version 3 also accepts a short description: write "yellow helmet" and it segments all the yellow helmets, in photos and in videos.

```python
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

processor = Sam3Processor(build_sam3_image_model())       # needs a GPU and access to the weights
state = processor.set_image(Image.open("site.jpg"))
found = processor.set_text_prompt(state=state, prompt="yellow helmet")
print(len(found["masks"]), found["scores"])
```

To download the weights you must request access and accept the licence: read it before using it in a product.

It is large and slow. Its best use is often **preparing the annotations**: SAM makes the draft, a person corrects it, and with those masks you train a small U-Net that runs on the device.

### Cleaning the mask

The raw answer almost always has some specks: three pixels of "crack" in the middle of the wall, a hole inside a cell. A few rules after the model are worth as much as many epochs of training:

- **removing groups that are too small**: count the pixels of each group with `ndimage.label` and discard those below a size that cannot be real;
- **filling holes** in objects that by nature have none, with `ndimage.binary_fill_holes`;
- **joining nearby pieces**, for example a crack interrupted by one pixel, by widening the mask by a pixel and then narrowing it again (*closing*);
- **turning the mask into an outline**, if the result goes into a map or a technical drawing.

Do one rule at a time and measure before and after. A size threshold removes the specks, but also the newborn cracks, which may be the most important ones.

### Starting from an already trained encoder

As in transfer learning, half of the U-Net can arrive ready-made: in place of the encoder you put a ResNet trained on millions of photos. The decoder remains to be trained, but it is small. With a few hundred masks you usually gain several points compared with starting from zero, and training is shorter. Remember to normalise the photos the way that encoder expects.

### Huge images

A satellite photo 20,000 pixels wide does not fit in the GPU. You divide it into tiles, analyse them one at a time and put them back together. Near the borders of a tile the network sees only half the context and makes more mistakes, so tiles are made to **overlap** and in the shared areas you take an average that gives more weight to the centre. It is the exercise in the repo.

### How high can it go?

Have two experts mark the same edge: they will never agree to the pixel. If their Dice with each other is 0.88, that is more or less the ceiling. Before chasing decimals, measure it.

With thin objects it happens in an extreme way: on a crack 2 pixels wide, being off by one pixel halves Dice, and the measured length does not change at all. Always report **the quantity you need as well**: length, area, count.

## Where it breaks

- **Masks resized with averaging.** Between class 0 and class 2 a class 1 that never existed appears. For masks always use *nearest* interpolation.
- **Mirroring the photo and not the mask.** Geometric transformations must be applied to both, identically.
- **Dice computed photo by photo or all together.** They are two different numbers, and with empty photos they change a lot. Decide first, and write which one you use.
- **Masks saved as JPEG.** Compression invents intermediate values along the edges. Use PNG.
- **Sizes that do not divide.** With two halvings the side must be a multiple of 4, otherwise the maps of the bridges do not match.
- **Threshold left at 0.5.** It is a starting point. Try a few on validation, especially with small objects.

## Key terms

| Term | What it means |
|---|---|
| Semantic segmentation | One class for each pixel |
| Instance segmentation | A separate mask for each object |
| Panoptic segmentation | The two together |
| Mask | The image that says which pixels belong to what |
| Dice | Twice the shared pixels, divided by the sum of the pixels of the two masks |
| Encoder | The part that reduces the image and understands what is there |
| Decoder | The part that goes back to the original size |
| Skip connection | A bridge that carries details from the encoder to the decoder |
| Dice loss | A loss that looks only at the overlap |
| SAM | A family of models that cuts out any object |

## Exercise: Segment an image that is too large

A satellite photo can have hundreds of millions of pixels, and does not fit in the GPU's memory. You cut it into *tiles* that overlap a little, process them one at a time and rebuild the result without visible seams.

- **`starts`** says from which pixel each tile starts along one side. The last one must be moved back, so that it ends exactly at the border. *Hint: tiles advance by `tile - overlap`; use `range` and add the last one by hand.*
- **`predict_tiled`** rebuilds the map. Where two tiles overlap you take a weighted average: the center of a tile counts more than its border, because there the network sees less context. *Hint: keep two matrices, the sum of the predictions multiplied by the weights and the sum of the weights. Divide at the end.*
- **`mean_dice`** computes the average Dice. If there is nothing to find in a photo and the model finds nothing, the mark is 1. *Hint: it is the only case in which the denominator is zero.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 26
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A real mask has 100 pixels, the answer 80, they share 60. What are Dice and IoU? *Hint: the pixels covered in all are 100 + 80 − 60.*
2. **One more level.** Add a third level to the U-Net. Does it improve? What happens if the photo is 60 × 60? *Hint: you need another pair of `down` and `up`, and the side must be a multiple of 8.*
3. **Rarer cracks.** In `photos` leave half the images without a crack and try again with and without Dice loss. *Hint: with empty masks also look at how many pixels it invents.*
4. **Difficult cells.** In step 7 bring two centres closer until the cores merge. At what distance does it happen? *Hint: also try changing the value 0.7.*

**Done when** on a public dataset of cracks or cells you have trained a U-Net with a ready-made encoder and report, beyond Dice, the percentage error on length or count, measured on images from another source.

## Check your understanding

**1. Cracks cover 2% of the pixels. A model always answers "no crack". What is its accuracy?**

- **A.** 98%
- **B.** 50%
- **C.** 2%

<details>
<summary>Answer</summary>

**A.** It is right on all the background, which is 98%. Dice instead is 0, because it did not find a single crack pixel.

</details>

**2. What are the skip connections in a U-Net for?**

- **A.** To make training faster
- **B.** To bring back to the decoder the fine details lost in the reductions
- **C.** To reduce the parameters

<details>
<summary>Answer</summary>

**B.** At the bottom of the U the map is small and knows what is there, but not exactly where. The details come over the bridges.

</details>

**3. You must count cells that touch. What do you need?**

- **A.** A semantic mask
- **B.** A classifier
- **C.** Instance segmentation, or a step that separates the cells

<details>
<summary>Answer</summary>

**C.** The semantic mask says "cell" for all the pixels: two attached cells become a single blob.

</details>

**4. You resize a mask with classes 0, 1 and 2. Which interpolation do you use?**

- **A.** Bilinear
- **B.** Nearest
- **C.** It makes no difference

<details>
<summary>Answer</summary>

**B.** Bilinear would average: between 0 and 2 a 1 would appear, a class that is not there.

</details>

**5. Two expert annotators have a Dice of 0.88 with each other. Your model reaches 0.87. What do you think?**

- **A.** It is close to the maximum measurable with this data
- **B.** It needs a larger model
- **C.** The masks should be thrown away

<details>
<summary>Answer</summary>

**A.** If not even people agree more than this, a higher Dice would only mean imitating the habits of one of them.

</details>

## Go deeper

- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [SAM 3: Segment Anything with Concepts](https://github.com/facebookresearch/sam3)
- [nnU-Net](https://github.com/MIC-DKFZ/nnUNet)

---

[← 25. Measuring a detector: AP, mAP and what they hide](../25-detection-metrics/README.md) &nbsp;·&nbsp; [27. Tracking: following objects in a video →](../27-tracking/README.md)
