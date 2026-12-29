[Computer Vision Engineer from scratch](../../../README.md) / [Classifying images](../README.md)

# Data augmentation: teaching what does not matter

You have photos taken at noon and in production they arrive in the evening, tilted and cut off. Change the photos you have to prepare the model, without changing the right answer by mistake.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 130 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/19-image-augmentation/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-augmentation)

## Why you need it

A company gives you 400 photos of road signs, taken by a very tidy technician: noon, sign straight and in the middle. You train the model, it gets 100% on the test. You mount it on a van.

![The photos of training and those that arrive afterwards](figures/worlds.en.svg)

*The van also drives in the evening, hits potholes and does not put the sign in the middle.*

On the van things go like this: in the evening 62% right answers, with tilted photos 83%, with the sign off centre 33%. Little better than guessing among four signs.

Collecting photos in every condition would be the best solution, but it takes months. There is a faster road: **take the photos you have and change them**. A darkened photo looks like an evening photo. A rotated one looks as if it was taken from a crooked van. You already know the label, because the sign is still the same.

It is called **data augmentation**, and in this lesson you will see that for each of those three conditions there is a change that takes it to 100%. Used badly, though, it does damage: one wrong choice is enough, and the model starts mixing up "give way" and "danger".

## How it works

### A model learns coincidences too

The model does not know what matters. It looks for any regularity that helps it answer, and in the technician's photos there were three that have nothing to do with it: the strong light, the straight sign, the position in the middle. Nobody told it they are accidental.

Data augmentation tells it by example. If it sees the same sign bright and dark, straight and tilted, and the answer never changes, the only way of always answering right is to **ignore** light and rotation. We say it becomes **invariant** to those changes.

![From one photo, as many as you like](figures/variants.en.svg)

*The changes are drawn at random each time, during training. Nothing is saved to disk.*

In practice at each epoch the model sees new versions. With 40 epochs, 400 photos become 16,000 images, all different. But be careful: they are 16,000 variations of the **same 400 signs**. A type of sign you never photographed will not appear.

### Two families of changes

**Photometric.** They change the values of the pixels, not the position: brightness, contrast, colour, blur, noise, compression. The simplest is

$$\text{new} = a \cdot \text{old} + b$$

where $a$ changes the contrast and $b$ the brightness.

**Geometric.** They move the pixels: mirroring, rotating, cropping, enlarging, changing perspective. For a rotation by an angle $\alpha$, the new pixel $(x', y')$ takes its value from:

$$\begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{bmatrix} \begin{bmatrix} x' \\ y' \end{bmatrix}$$

It is the question "where do you come from?" you already used to see the road from above.

The difference matters when annotations have a position. If you look for objects, each photo has its **bounding boxes**, the rectangles around the objects. Darkening the photo does not touch them. Mirroring it does.

![If the photo moves, its boxes must move with it](figures/boxes.en.svg)

*The mistake in the middle gives no message: training goes on and teaches something wrong. Photo by danielbuechele, CC BY 2.0.*

To mirror a box in a photo of width $w$:

$$x_1' = w - x_2 \qquad x_2' = w - x_1$$

Note the swap: the side that was on the right is now on the left.

### The question to ask every time

Before adding a change ask yourself two things:

1. **Would someone looking at the changed photo still give the same answer?**
2. **Could a photo like this really arrive?**

![The first change keeps the meaning, the second one makes it another sign](figures/mirror.en.svg)

*The give way sign upside down is the danger one.*

The answers depend on the problem, not on the photo:

| Change | Fine for | A mistake for |
|---|---|---|
| Mirror left to right | Animals, fruit, cars | Text, arrows, left and right in the human body |
| Upside down | Satellite photos, cells under a microscope | Almost all photos taken on the ground |
| Changing hue | Recognising a car | Telling whether a tomato is ripe |
| Crop | Large objects | A small defect that could end up outside |

### Mixing several photos

There are techniques that combine different examples, and at first sight they look absurd.

![Three ways of combining several photos](figures/mixes.en.svg)

*In mixup and CutMix the label becomes a mixture too.*

- **mixup** blends two photos in transparency. With a share $\lambda$ of the first, the label is $\lambda$ "no entry" and $1 - \lambda$ "priority".
- **CutMix** pastes a rectangle of one onto the other. The share is the area pasted.
- **Mosaic** puts four side by side, with all their boxes. It is widely used in object detection, because it shows smaller objects in different contexts.

The photos are not realistic, so they break the second question. Yet they work, because they force the model to be less sure of itself and not to decide from a single detail. They should be tried, not taken for granted.

## Build it

### Step 1: two worlds

`sign` draws a sign, with three knobs: light, tilt, shift. Training uses only strong light and a straight, centred sign. Then we prepare **one test for each condition**, instead of just one.

```python
import math, torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

SIZE = 24
NAMES = ["yield", "danger", "no entry", "priority"]
RED, WHITE, YELLOW = torch.tensor([[0.8, 0.1, 0.1], [0.9, 0.9, 0.9], [0.9, 0.75, 0.1]])

def sign(kind, light=1.0, angle=0.0, shift=0.0):
    """One road sign: `light` is how bright it is, `angle` how tilted, `shift` how far off centre"""
    yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    r = 7.5 + 1.5 * torch.rand(())
    cy, cx = SIZE / 2 - 0.5 + shift * (2 * torch.rand(2) - 1)
    a = math.radians(angle)
    dy, dx = (yy - cy) / r, (xx - cx) / r
    y, x = math.cos(a) * dy - math.sin(a) * dx, math.sin(a) * dy + math.cos(a) * dx
    v = -y if kind == 0 else y                                   # "yield" is "danger" upside down
    if kind < 2:
        shape, inner = (v < 0.8) & (v > 2.2 * x.abs() - 1), (v < 0.55) & (v > 2.2 * x.abs() - 0.5)
    elif kind == 2:
        shape, inner = x ** 2 + y ** 2 < 0.9, (y.abs() < 0.2) & (x.abs() < 0.65)
    else:
        shape, inner = x.abs() + y.abs() < 1, x.abs() + y.abs() < 0.6
    img = (0.2 + 0.6 * torch.rand(3))[:, None, None] * torch.ones(3, SIZE, SIZE)
    img = torch.where(shape, (WHITE if kind == 3 else RED)[:, None, None], img)
    img = torch.where(inner, (YELLOW if kind == 3 else WHITE)[:, None, None], img)
    return (img * light + 0.05 * torch.randn(3, SIZE, SIZE)).clamp(0, 1)

def album(n, **how):
    y = torch.randint(0, 4, (n,))
    return torch.stack([sign(k, **{name: f() for name, f in how.items()}) for k in y.tolist()]), y

def between(a, b):
    return lambda: (a + (b - a) * torch.rand(())).item()

X, y = album(400, light=between(0.9, 1.1))                       # noon, straight, centred
tests = {"as in training": album(400, light=between(0.9, 1.1)),
         "evening": album(400, light=between(0.06, 0.2)),
         "tilted": album(400, angle=lambda: 38 * (1 if torch.rand(()) > 0.5 else -1)),
         "off centre": album(400, shift=lambda: 5.0)}
print("training", tuple(X.shape), "| tests:", ", ".join(tests))
```
```text
training (400, 3, 24, 24) | tests: as in training, evening, tilted, off centre
```

### Step 2: the starting point

A small convolutional network. `train` receives a function, `change`, that alters each batch on the fly. For now it does nothing.

```python
def network():
    return nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.BatchNorm2d(16), nn.ReLU(),
                         nn.Conv2d(16, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                         nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
                         nn.Flatten(), nn.Linear(64 * 9, 4))

def train(change=lambda x: x, epochs=40, seed=0):
    """`change` is applied to every batch: the network never sees the same photo twice"""
    torch.manual_seed(seed)
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.01)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(50):
            loss = F.cross_entropy(net(change(X[i])), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def report(net):
    return [(net(a).argmax(1) == b).float().mean().item() for a, b in tests.values()]

print("                " + "  ".join(f"{name:>14}" for name in tests))
print("no augmentation " + "  ".join(f"{v:14.0%}" for v in report(train())))
```
```text
                as in training         evening          tilted      off centre
no augmentation           100%             62%             83%             33%
```

The first column is the one you would have put in the presentation. The other three are those that matter.

The 33% of the off-centre sign may surprise you: weren't convolutional networks supposed to cope with moves? Yes, but this one ends with `Flatten` instead of global pooling. As you saw in the lesson on convolutions, that way the final layer learns each position separately.

### Step 3: the changes

`light` multiplies and adds two numbers drawn at random, **different for each photo** of the batch. `move` builds for each one a small matrix with rotation and shift. `grid_sample` fetches the values, with the interpolation between the four neighbouring pixels you already know.

```python
def light(x):
    """Each photo gets its own brightness and contrast"""
    n = len(x)
    gain = torch.empty(n, 1, 1, 1).uniform_(0.08, 1.2)
    bias = torch.empty(n, 1, 1, 1).uniform_(-0.05, 0.1)
    return (x * gain + bias + 0.03 * torch.randn_like(x)).clamp(0, 1)

def move(x, degrees=0.0, pixels=0.0):
    """Rotate and shift. For each new pixel: where do you come from?"""
    n = len(x)
    a = torch.empty(n).uniform_(-degrees, degrees) * math.pi / 180
    t = torch.empty(n, 2).uniform_(-pixels, pixels) * 2 / SIZE   # the side goes from -1 to 1
    matrix = torch.stack([torch.stack([a.cos(), -a.sin(), t[:, 0]], 1),
                          torch.stack([a.sin(), a.cos(), t[:, 1]], 1)], 1)
    where = F.affine_grid(matrix, x.shape, align_corners=False)
    return F.grid_sample(x, where, padding_mode="border", align_corners=False)

turn = lambda x: move(x, degrees=45)
shift = lambda x: move(x, pixels=5)
print(light(X[:8]).shape, turn(X[:8]).shape, shift(X[:8]).shape)
```
```text
torch.Size([8, 3, 24, 24]) torch.Size([8, 3, 24, 24]) torch.Size([8, 3, 24, 24])
```

### Step 4: which change helps where

One training per recipe, and one row of the table each.

```python
def table(recipes):
    for name, change in recipes.items():
        print(f"{name:<16}" + "  ".join(f"{v:14.0%}" for v in report(train(change))))

everything = lambda x: light(move(x, degrees=45, pixels=5))
table({"light": light, "turn": turn, "shift": shift, "everything": everything})
print("everything, 4x  " + "  ".join(f"{v:14.0%}" for v in report(train(everything, epochs=160))))
```
```text
light                     100%            100%             75%             29%
turn                      100%             73%            100%             34%
shift                     100%             23%             70%            100%
everything                100%             79%             82%             99%
everything, 4x            100%             83%             96%            100%
```

![Right answers for each augmentation and each kind of photo](figures/table.en.svg)

*Read it by columns: each problem has its cure.*

Three things to notice:

- **Each change cures its own problem.** Light takes the evening from 62% to 100%, rotation takes tilted photos to 100%, shift the off-centre ones.
- **It can make the rest worse.** With shift alone the evening collapses to 23%. The model focused on something else, and nobody asked it to cope with the dark.
- **All together need more time.** In 40 epochs the result is halfway there. With four times as many it improves everywhere, although the evening stops at 83%.

The last point is the honest part of the story: in the evening the model with all the changes does worse than the one with light alone. Asking to be robust to everything has a price. You pay it with longer training, larger networks, or by choosing only the changes you really need.

### Step 5: the wrong change

We turn half the photos upside down and try the model on the easy photos, the noon ones.

```python
upside_down = lambda x: torch.where(torch.rand(len(x), 1, 1, 1) < 0.5, x.flip(2), x)
net = train(upside_down)
images, labels = tests["as in training"]
with torch.no_grad():
    guess = net(images).argmax(1)
for k, name in enumerate(NAMES):
    print(f"{name:<9} right {(guess[labels == k] == k).float().mean():.0%}")
```
```text
yield     right 36%
danger    right 44%
no entry  right 100%
priority  right 100%
```

The two signs that are round or symmetrical do perfectly well. "Give way" and "danger" fell below 50%, that is worse than a coin. The model is not poor: we showed it identical triangles with two different labels, and it did what it could.

Without looking at the signs one by one you would have seen only an accuracy of about 70%, and might have looked for the culprit elsewhere.

### Step 6: moving the boxes too

A fake street with two bright objects. To check the boxes we use a simple test: how much of the rectangle is really covered by the object?

```python
def flip(img, boxes):
    """Mirror left and right; boxes are x1, y1, x2, y2"""
    side = img.shape[2]
    x1, y1, x2, y2 = boxes.unbind(1)
    return img.flip(2), torch.stack([side - x2, y1, side - x1, y2], 1)

def crop(img, boxes, top, left, h, w, visible=0.3):
    """Cut a rectangle; drop the objects of which too little is left"""
    area = lambda b: (b[:, 2] - b[:, 0]).clamp(0) * (b[:, 3] - b[:, 1]).clamp(0)
    moved = boxes - torch.tensor([left, top, left, top])
    cut = torch.stack([moved[:, 0].clamp(0, w), moved[:, 1].clamp(0, h),
                       moved[:, 2].clamp(0, w), moved[:, 3].clamp(0, h)], 1)
    return img[:, top:top + h, left:left + w], cut[area(cut) / area(boxes) >= visible]

street = torch.full((3, 100, 160), 0.2)
boxes = torch.tensor([[20, 30, 50, 60], [120, 10, 150, 40]])
for x1, y1, x2, y2 in boxes.tolist():
    street[:, y1:y2, x1:x2] = 0.9

def bright_share(img, boxes):
    """How much of each box is really covered by the object"""
    return [round((img[0, b[1]:b[3], b[0]:b[2]] > 0.5).float().mean().item(), 2)
            for b in boxes.tolist()]

print("flip with its boxes  ", bright_share(*flip(street, boxes)))
print("flip, boxes forgotten", bright_share(street.flip(2), boxes))
img, kept = crop(street, boxes, 0, 0, 100, 125)
print("crop: from", len(boxes), "boxes to", len(kept), "| covered", bright_share(img, kept))
```
```text
flip with its boxes   [1.0, 1.0]
flip, boxes forgotten [0.22, 0.22]
crop: from 2 boxes to 1 | covered [1.0]
```

With the boxes updated the coverage is 100%, forgetting them 22%. A three-line check like this is worth keeping in the project.

The crop removed the second object: only a sixth of it was left inside. Keeping a box on a 5-pixel strip would teach that the strip is a car. The threshold (here 30% visible) is your choice.

### Step 7: mixup

The share is drawn from a **Beta** distribution, which produces numbers between 0 and 1. With strength 0.4 values close to 0 or 1 come out most of the time: one photo dominates and the other shows through.

```python
def mixup(x, y, strength=0.4):
    """Blend each photo with another one, and their answers in the same proportion"""
    share = torch.distributions.Beta(strength, strength).sample().item()
    other = torch.randperm(len(x))
    target = F.one_hot(y, 4).float()
    return share * x + (1 - share) * x[other], share * target + (1 - share) * target[other]

torch.manual_seed(1)
mixed, target = mixup(X[:4], y[:4])
print("answers", [NAMES[k] for k in y[:4]])
print(target.numpy().round(2))
```
```text
answers ['yield', 'priority', 'danger', 'yield']
[[1.  0.  0.  0. ]
 [0.2 0.  0.  0.8]
 [0.  0.8 0.  0.2]
 [0.8 0.2 0.  0. ]]
```

The second row says: 80% "priority" and 20% "yield". Cross-entropy accepts answers like these too, with shades. The first photo was mixed with itself: it happens, and does no harm.

Run it: `python learn.py run 19`.

## In production

### With libraries

There is no need to rewrite everything. **Albumentations** and **`torchvision.transforms.v2`** have dozens of ready-made changes and move photos, boxes, masks and points together:

```python
import albumentations as A

training = A.Compose([
    A.RandomResizedCrop(size=(640, 640), scale=(0.5, 1.0), p=1.0),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
    A.OneOf([A.MotionBlur(blur_limit=7), A.GaussianBlur()], p=0.2),
    A.ImageCompression(quality_range=(40, 95), p=0.3),
], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"], min_visibility=0.3))

out = training(image=image, bboxes=boxes, labels=labels)
```

`format` matters. `pascal_voc` means `x1, y1, x2, y2` in pixels, other formats use centre and sides or values between 0 and 1. Get it wrong and the boxes end up in absurd places.

### A method for choosing

1. **Start from the mistakes.** Collect the photos the model gets wrong in production and group them: dark, blurred, cut off, far away.
2. **Prepare a test for each group**, made of real photos.
3. **Add one change at a time**, the one that imitates a group, and look at the whole table.
4. **Look at 50 changed photos.** If you struggle, you went too far.
5. **Confirm with real photos.** A darkened photo is not an evening photo: street lamps, reflections and headlights are missing. If the improvement on real photos is small, it is time to collect some.

### Synthetic data

When a situation is rare or dangerous, for example a child crossing at night, images can be generated: with a 3D engine, by pasting cut-out objects onto new backgrounds, or with a generative model. The advantage is that annotations come free and perfect. The limit is the distance from the real world, which shrinks by **mixing** synthetic and real photos. The test must always be done on real photos only. We come back to this in the lesson on data.

### Augmentation at test time

It can also be used when answering: show the model the normal photo and the mirrored one, and take the average. It is called **test-time augmentation**, often gains something and costs twice the time. It makes sense for an X-ray, much less for live video.

## Where it breaks

- **The same change for the whole batch.** If you draw one number for 50 photos, you get much less variety. Draw one value per photo.
- **The same random numbers in every process.** Data loading uses several processes in parallel, and if they all start from the same seed they produce the same variations. It happens above all with NumPy's global generator.
- **Changing before splitting.** Versions of the same photo end up in both training and test, and the result is too good to be true.
- **Changing validation too.** The numbers vary at each round and can no longer be compared. Only resize and normalisation there.
- **Cutting the object out.** With too small a crop only the background is left, but the label still says "defect".
- **Using it instead of data.** A class with 12 photos remains a class with 12 photos, even rotated a thousand times. Go and take another 50.

## Key terms

| Term | What it means |
|---|---|
| Data augmentation | Changing the examples without changing the right answer |
| Invariance | The answer stays the same when something unimportant changes |
| Photometric change | Changes the values of the pixels, not their position |
| Geometric change | Moves the pixels, and so boxes and masks too |
| Bounding box | The rectangle around an object |
| mixup | Blends two photos and their labels |
| CutMix | Pastes a piece of one photo onto another |
| Mosaic | Puts four photos side by side with all their boxes |
| Synthetic data | Generated images, with annotations already done |
| Test-time augmentation | Averaging the answers over several versions of the same photo |

## Exercise: Rotate the boxes and mix two photos

Turning a photo is one line of code. Turning its boxes correctly too is where mistakes happen.

- **`rotate90`** rotates photo and boxes by 90 degrees, once or more. *Hint: do a quarter turn at a time and draw on paper where the top left corner ends up.*
- **`rotate_boxes`** rotates the boxes by any angle. *Hint: rotate the four corners, then take the straight rectangle that contains them all.*
- **`cutmix`** pastes a piece of one photo onto another and mixes the labels. *Hint: if the rectangle sticks out of the border less of it is pasted; for the label what counts is the area really pasted.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 19
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** In a 640 × 480 photo a box is `(100, 50, 220, 300)`. Where does it go after a left-right mirror? And after an upside-down one? *Hint: in the second case the ys change.*
2. **A different network.** Replace `Flatten` with `AdaptiveMaxPool2d(1)` and redo the table. Is the shift still needed? *Hint: the final layer receives 64 numbers.*
3. **Fog.** Write a change that brightens and flattens the contrast, prepare a test with fog and measure how much it helps. *Hint: mix the photo with white, by a random amount.*
4. **Only what is needed.** Find the lightest recipe that takes all four columns above 95%. *Hint: narrow the ranges, not just the number of changes.*

**Done when** you have taken a classifier of yours, photographed a test with dark, blurred and tilted photos, and have a table that says which change helps which condition and how much is lost on normal photos.

## Check your understanding

**1. The model gets 100% on the test but 62% in the evening. What does it tell you?**

- **A.** That the test contained no evening photos, so it was not measuring production
- **B.** That the model is too small
- **C.** That batch norm is wrong

<details>
<summary>Answer</summary>

**A.** A test like the training set does not show what happens when conditions change. You need photos for each condition you expect.

</details>

**2. Which of these changes is NOT suitable for reading handwritten digits?**

- **A.** A rotation of 5 degrees
- **B.** A slight change in brightness
- **C.** Turning the image upside down

<details>
<summary>Answer</summary>

**C.** A 6 upside down is a 9. The change alters the answer, but the label stays the old one.

</details>

**3. You flip a photo 160 pixels wide left to right. The box went from x = 20 to x = 50. Where does it go now?**

- **A.** From 20 to 50
- **B.** From 110 to 140
- **C.** From 140 to 110

<details>
<summary>Answer</summary>

**B.** The new left side comes from the old right one: 160 − 50 = 110. And the right one from 160 − 20 = 140.

</details>

**4. You apply many changes together and the result gets a little worse everywhere. What do you try first?**

- **A.** Removing data augmentation
- **B.** Training for longer: the task has become harder
- **C.** Increasing the changes further

<details>
<summary>Answer</summary>

**B.** With photos that are always different the network has more to learn. If the training loss is still high, it has not finished.

</details>

**5. When is data augmentation applied?**

- **A.** Before splitting into training and test, so there are more photos
- **B.** On the test too, to make it harder
- **C.** Only on the training photos, after separating them from the test

<details>
<summary>Answer</summary>

**C.** If you change them before splitting, two versions of the same photo end up in the two groups, and the model is tested on something it has already seen.

</details>

## Go deeper

- [Albumentations: documentation](https://albumentations.ai/docs/)
- [torchvision transforms v2](https://docs.pytorch.org/vision/stable/transforms.html)
- [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412)

---

[← 18. ResNet: how to train very deep networks](../18-resnet/README.md) &nbsp;·&nbsp; [20. Transfer learning: starting from a network that already knows how to look →](../20-transfer-learning/README.md)
