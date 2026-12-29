[Computer Vision Engineer from scratch](../../../README.md) / [Actions, 3D and robots](../README.md)

# Pose estimation: from joints to angles

A box says where a person is, not what they are doing. You build a network that finds seven joints, measure the knee angle, count squats and work out how a box is turned.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-actions-3d-and-robots/29-pose-estimation/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/pose-estimation)

## Why you need it

A physiotherapy app must say whether you are doing your squats well. You already have a detector: it finds the person and draws a box around them. But the box of someone standing and that of someone with a crooked back are almost identical.

What you need is **the point where hip, knee and ankle are**. With three points you have an angle, with an angle you know how low you went, and if you follow it over time you count the repetitions.

Finding these points is called **pose estimation**. The points are called **keypoints**. It is used by fitness apps, by those who analyse athletes' movements, by systems that notice a fall, by character animation in video games. And it is not only about people: a robot that must grab a box needs to know how it is turned.

In this lesson you build a network that finds seven joints in very noisy photos, discover why it pays to have it draw maps, count squats without being fooled by trembling, and at the end compute the position of a box in space.

## How it works

### From the photo to the points

![A person becomes seven points](figures/joints.en.svg)

*On the left the photo, on the right the right answer: seven pairs of numbers, x and y.*

Real systems usually use 17 points, those of the **COCO** dataset: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles. Some find 33, others more than 130, including the fingers. The idea is the same: a fixed list of points, always in the same order.

### Three points make an angle

The angle in the knee is the one between two arrows: one goes from the knee to the hip, the other from the knee to the ankle. You already know it: it is the cosine of the first lesson, the dot product divided by the two lengths.

$$\cos\theta = \frac{u \cdot v}{\lVert u \rVert \, \lVert v \rVert}$$

$u$ and $v$ are the two arrows, $\theta$ (theta) is the angle. Straight leg: about 180 degrees. Thigh parallel to the floor: about 90.

### Asking for numbers or asking for maps?

The most obvious road: the photo goes in, 14 numbers come out. It works, but badly. The network must turn "I saw a knee in that area" into "x = 37.4", and a convolution is not made for this. A convolution asks the same question at every point of the image.

So we ask it a suitable question: **"is there a knee here?"**, repeated at every point. The answer is an image, bright where the knee is and dark elsewhere. It is called a **heatmap**. One per joint.

![The network lights up the place where it sees each joint](figures/maps.en.svg)

*The maps drawn by the network we will train shortly.*

For training we need the right map. Lighting a single pixel would be too strict: missing it by one would cost as much as missing it by thirty. So we draw a soft spot, a **Gaussian**:

$$H(x, y) = e^{-\frac{(x - x_0)^2 + (y - y_0)^2}{2\sigma^2}}$$

$(x_0, y_0)$ is the true position, where the formula is 1. Moving away, the value falls towards 0. $\sigma$ (sigma) decides how wide the spot is.

### Several people in the same photo

If there are three people, the "knee" map has six spots. Whose are they? There are three strategies:

- **top-down**: a detector finds the people, then each one is cropped and their pose estimated. It is precise, but time grows with the number of people;
- **bottom-up**: all the joints in the photo are found, then those of the same person are connected. Time changes little with the crowd, but the connections can be wrong;
- **one-stage**: a detector that, together with the box, also gives the keypoints. It is fast and simple to use.

### How serious is a mistake?

Are eight pixels of error few or many? It depends on two things: how large the person is, and which point we are talking about. An eye can be seen precisely. The hip is covered by clothes, and not even two doctors would put the point on the same pixel.

![The same mistake, in red, matters more on an eye and on a far person](figures/oks.en.svg)

*The circle of the eye is small, that of the hip large. If the person is far away both shrink.*

**OKS** (*Object Keypoint Similarity*) puts the two together and gives a mark from 0 to 1. It has the same role as IoU for boxes: you set a threshold, count the right ones, compute mAP.

## Build it

### Step 1: the knee angle

Three points in pixels. `np.clip` keeps the cosine between −1 and 1: because of rounding it sometimes comes out as 1.0000001, and the arccosine would fail.

```python
import numpy as np
import torch
from scipy.optimize import least_squares
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

def angle(a, b, c):
    """The angle in b, in degrees, between the segments b-a and b-c"""
    u, v = np.subtract(a, b), np.subtract(c, b)
    cos = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

hip, knee, ankle = (100, 100), (104, 160), (100, 220)            # x, y in pixels
print(f"standing:  {angle(hip, knee, ankle):.0f} degrees")
print(f"squatting: {angle((60, 150), knee, ankle):.0f} degrees")
```
```text
standing:  172 degrees
squatting: 99 degrees
```

### Step 2: people made of sticks

Each person is seen from the side, with random angles for back, arm and leg. For each pixel we compute the distance from the nearest stick: if it is less than 1.6 the pixel lights up. Then we add a good deal of noise. The advantage of made-up data is that we know the exact position of every joint.

```python
JOINTS = ["head", "neck", "hip", "elbow", "hand", "knee", "foot"]
BONES = [(0, 1), (1, 2), (1, 3), (3, 4), (2, 5), (5, 6)]
SIZE = 64

def people(n):
    """n side views of a person, drawn with sticks: noisy photos and the true joints"""
    tilt = lambda low, high: torch.deg2rad(torch.empty(n).uniform_(low, high))
    def step(start, a, length):
        return start + length * scale * torch.stack([a.sin(), a.cos()], 1)
    scale = torch.empty(n, 1).uniform_(0.8, 1.1)
    neck = torch.stack([torch.empty(n).uniform_(24, 40), torch.empty(n).uniform_(14, 20)], 1)
    head, hip = step(neck, tilt(150, 210), 7), step(neck, tilt(-25, 25), 17)
    elbow = step(neck, tilt(-80, 80), 10); hand = step(elbow, tilt(-110, 110), 9)
    knee = step(hip, tilt(-10, 80), 12); foot = step(knee, tilt(-60, 10), 12)
    joints = torch.stack([head, neck, hip, elbow, hand, knee, foot], 1)
    grid = torch.stack(torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="xy"), -1)
    photo = torch.zeros(n, SIZE, SIZE)
    for a, b in BONES:                                           # how far each pixel is from it
        A, along = joints[:, a, None, None], (joints[:, b] - joints[:, a])[:, None, None]
        t = (((grid - A) * along).sum(-1) / (along ** 2).sum(-1)).clamp(0, 1)[..., None]
        photo = torch.maximum(photo, ((grid - A - t * along).norm(dim=-1) < 1.6).float())
    photo = torch.maximum(photo, ((grid - head[:, None, None]).norm(dim=-1) < 3.5).float())
    return photo[:, None] + 0.35 * torch.randn(n, 1, SIZE, SIZE), joints

X, J = people(1000)
Xt, Jt = people(300)
print("photos:", tuple(X.shape), "| joints:", tuple(J.shape))
```
```text
photos: (1000, 1, 64, 64) | joints: (1000, 7, 2)
```

### Step 3: the spot to imitate

`heatmaps` draws a 32 × 32 map for each joint, half the photo per side: it is enough, and costs a quarter of the computation. Look at the numbers around a point in (20, 12): 100 in the centre, 80 beside it, 41 two cells away.

```python
def heatmaps(joints, spread=1.5):
    """One 32 x 32 map per joint: 1 on the joint, falling to 0 around it"""
    r = torch.arange(SIZE // 2)
    x, y = joints[..., 0, None, None] / 2, joints[..., 1, None, None] / 2
    return torch.exp(-((r[None, :] - x) ** 2 + (r[:, None] - y) ** 2) / (2 * spread ** 2))

one = heatmaps(torch.tensor([[[20.0, 12.0]]]))[0, 0]             # a joint in (20, 12)
print((one[4:9, 7:14] * 100).round().int())
```
```text
tensor([[  6,  17,  33,  41,  33,  17,   6],
        [ 11,  33,  64,  80,  64,  33,  11],
        [ 14,  41,  80, 100,  80,  41,  14],
        [ 11,  33,  64,  80,  64,  33,  11],
        [  6,  17,  33,  41,  33,  17,   6]], dtype=torch.int32)
```

### Step 4: two networks, same job

`Maps` is a small U, a relative of the segmentation one: it goes down, comes up and places side by side the maps of the three sizes. `Numbers` flattens everything and gives 14 numbers. Same data, same epochs.

```python
def layer(i, o, step=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, step, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())

class Maps(nn.Module):
    """A small U: it ends with one map per joint"""
    def __init__(self, c=16):
        super().__init__()
        self.a, self.b = layer(1, c, 2), nn.Sequential(layer(c, 2 * c, 2), layer(2 * c, 2 * c))
        self.c = nn.Sequential(layer(2 * c, 3 * c, 2), layer(3 * c, 2 * c))
        self.last = nn.Sequential(layer(5 * c, 2 * c), nn.Conv2d(2 * c, len(JOINTS), 1))
    def forward(self, x):
        a = self.a(x); b = self.b(a); c = self.c(b)
        up = lambda t: F.interpolate(t, size=32, mode="bilinear")
        return self.last(torch.cat([a, up(b), up(c)], 1))

class Numbers(nn.Module):
    """The direct road: photo in, 14 numbers out"""
    def __init__(self, c=16):
        super().__init__()
        self.net = nn.Sequential(layer(1, c, 2), layer(c, 2 * c, 2), layer(2 * c, 3 * c, 2),
                                 nn.Flatten(), nn.Linear(3 * c * 64, 128), nn.ReLU(),
                                 nn.Linear(128, 2 * len(JOINTS)))
    def forward(self, x): return self.net(x).view(-1, len(JOINTS), 2)

def train(net, target, epochs=10):
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(32):
            loss = F.mse_loss(net(X[i]), target[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

def peak(maps):
    """The brightest cell of each map, back in pixels of the photo"""
    best = maps.flatten(2).argmax(-1)
    return torch.stack([best % 32, best // 32], -1).float() * 2

direct, maps = train(Numbers(), J / SIZE), train(Maps(), heatmaps(J) * 10)
with torch.no_grad():
    by_numbers, seen = direct(Xt) * SIZE, maps(Xt)
error = lambda guess: (guess - Jt).norm(dim=-1)                  # distance from the true joint
for name, guess in (("14 numbers", by_numbers), ("heatmaps", peak(seen))):
    e = error(guess)
    print(f"{name:<11} average error {e.mean():.2f} pixels |",
          f"within 3 pixels {(e < 3).float().mean():.0%}")
```
```text
14 numbers  average error 3.22 pixels | within 3 pixels 54%
heatmaps    average error 1.23 pixels | within 3 pixels 96%
```

![Asking for coordinates gives a rough skeleton, maps give a precise one](figures/compare.en.svg)

*The network on the left has understood more or less where the person is. The one on the right follows the sticks.*

The average error goes from 3.2 to 1.2 pixels. Within 3 pixels of the truth there are 54% of the joints with numbers and 96% with maps. It is not an absolute rule: with a lot of data and a loss designed on purpose the direct road holds its own. But with little data maps almost always win.

### Step 5: finer than a cell

`peak` chooses the brightest cell. But each cell is worth 2 pixels, so even a perfect network would be a little off. The spot however contains extra information: if the cell on the right is lighter than the one on the left, the true centre is shifted to the right. We average the nearby positions, weighted by brightness.

```python
def refine(maps):
    """Average of the cells around the peak, weighted by brightness: finer than a single cell"""
    cell = (peak(maps) / 2).long(); out = torch.zeros(*cell.shape)
    for i, j in np.ndindex(*cell.shape[:2]):
        cx, cy = cell[i, j].tolist()
        x0, x1, y0, y1 = max(cx - 2, 0), min(cx + 3, 32), max(cy - 2, 0), min(cy + 3, 32)
        w = maps[i, j, y0:y1, x0:x1].clamp(min=0)
        out[i, j, 0] = (w.sum(0) * torch.arange(x0, x1)).sum() / w.sum()
        out[i, j, 1] = (w.sum(1) * torch.arange(y0, y1)).sum() / w.sum()
    return out * 2

fine = refine(seen)
print(f"brightest cell {error(peak(seen)).mean():.2f} pixels,",
      f"with the average {error(fine).mean():.2f}")
for name, e in zip(JOINTS, error(fine).mean(0)): print(f"  {name:<6}{e:.2f}")
```
```text
brightest cell 1.23 pixels, with the average 0.94
  head  0.45
  neck  0.69
  hip   1.09
  elbow 1.22
  hand  1.82
  knee  0.70
  foot  0.63
```

The error drops from 1.23 to 0.94 pixels **without retraining anything**. Look at the list too: the head is easy (0.45), the hand is the worst (1.82). It happens in real networks too. The hand is small, moves a lot and often ends up in front of the body. If your product depends on the wrists, the average over all points is telling you too nice a story.

### Step 6: the OKS mark

The sum for one point is again a Gaussian: squared distance, divided by the area of the person and by the tolerance of that point.

```python
def oks(guess, real, area, tolerance):
    """Object Keypoint Similarity: 1 = perfect. Each joint has its own tolerance"""
    d2 = ((np.asarray(guess, float) - real) ** 2).sum(-1)
    return np.exp(-d2 / (2 * area * (2 * np.asarray(tolerance)) ** 2)).mean()

eye, hip_ = 0.025, 0.107                                         # values used by COCO
for name, size in (("close person", 300), ("far person", 60)):
    print(name, "| 8 pixels off:",
          f"eye {oks([[8, 0]], [[0, 0]], size ** 2 / 2, [eye]):.2f},",
          f"hip {oks([[8, 0]], [[0, 0]], size ** 2 / 2, [hip_]):.2f}")
```
```text
close person | 8 pixels off: eye 0.75, hip 0.98
far person | 8 pixels off: eye 0.00, hip 0.68
```

Same error of 8 pixels, four different marks: from 0.98 for the hip of a close person to 0 for the eye of a far one.

### Step 7: counting squats

We simulate twenty seconds of knee angles, as a network would give them: a regular movement, a little trembling and six completely wrong frames. The squats are five.

```python
rng = np.random.default_rng(3)
t = np.arange(0, 20, 1 / 15)                                     # 20 seconds, 15 frames a second
true = 130 + 45 * np.cos(2 * np.pi * t / 4)                      # five squats
knee_angle = true + rng.normal(0, 9, len(t))
knee_angle[rng.choice(len(t), 6, replace=False)] = 60            # six frames badly wrong

def count(angles, down, up):
    """A squat is: go below `down`, then back above `up`"""
    done, low = 0, False
    for a in angles:
        if a < down: low = True
        elif a > up and low: done, low = done + 1, False
    return done

def median(a, k=7):
    """Each value becomes the middle one among itself and its neighbours"""
    return np.array([np.median(a[max(0, i - k // 2):i + k // 2 + 1]) for i in range(len(a))])

print("true squats: 5")
print("one threshold, raw angles:    ", count(knee_angle, 110, 110))
print("two thresholds, raw angles:   ", count(knee_angle, 100, 150))
print("two thresholds, median of 7:  ", count(median(knee_angle), 100, 150))
```
```text
true squats: 5
one threshold, raw angles:     15
two thresholds, raw angles:    6
two thresholds, median of 7:   5
```

![Five squats, once the noise is removed](figures/squats.en.svg)

*The grey line crosses each threshold many times. The green one does not.*

With a single threshold it counts 15. There are two remedies, and both are needed:

- **two thresholds**: you must go below 100 *and then* come back above 150. Trembling is not wide enough to make the whole trip. In electronics it is called **hysteresis**, and it is why a thermostat does not switch on and off all the time;
- **the median of 7 frames**: each value becomes the middle one among seven neighbours. A crazy frame disappears, while with an average it would leave a mark.

### Step 8: the pose of a box

A robot must pick up a box of 30 × 20 × 15 cm. A network like ours has found the 8 corners in the photo. Where is it, and how is it turned?

We need six numbers: three for the position, three for the rotation. You start from a guess, compute where the corners would fall in the photo (the projection of the lesson on camera geometry) and correct the six numbers until the difference is smallest. `least_squares` does exactly this. The problem is called **PnP**, *Perspective-n-Point*.

```python
f, center = 800, np.array([320, 240])
box = np.array([[x, y, z] for x in (0, .3) for y in (0, .2) for z in (0, .15)])     # metres

def turn(r):
    """Rotation by |r| radians around the direction of r"""
    a = np.linalg.norm(r) + 1e-12; x, y, z = r / a
    C = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * C + (1 - np.cos(a)) * C @ C

def project(pose):
    p = box @ turn(pose[:3]).T + pose[3:]
    return f * p[:, :2] / p[:, 2:] + center

real = np.array([0.4, -0.6, 0.2, 0.1, -0.05, 1.5])               # 3 for turning, 3 for position
corners = project(real) + rng.normal(0, 1, (8, 2))               # a network, 1 pixel off
found = least_squares(lambda p: (project(p) - corners).ravel(), [0, 0, 0, 0, 0, 1.0]).x
twist = np.degrees(np.linalg.norm(found[:3] - real[:3]))
off = 1000 * np.linalg.norm(found[3:] - real[3:])
print(f"position: {found[3:].round(3)} metres, {off:.0f} mm off")
print(f"rotation: about {twist:.1f} degrees off")
```
```text
position: [ 0.1   -0.049  1.504] metres, 4 mm off
rotation: about 0.4 degrees off
```

![Eight corners in the photo are enough to know where to grab the box](figures/pnp.en.svg)

*With corners off by about one pixel, the position is right to within 4 millimetres.*

Run it: `python learn.py run 29`.

## In production

### Which tool to use

| Situation | Where to start |
|---|---|
| App on a phone or in the browser, one person | **MediaPipe Pose Landmarker**: 33 points, in three dimensions too |
| Real time on a PC or Jetson | **RTMPose**, top-down, designed to run on a CPU too |
| Highest precision, with a GPU | **ViTPose**, an image transformer (the next module covers them) that draws heatmaps |
| You already have a YOLO detector | Its *pose* version, one-stage. Check the AGPL licence |
| Objects, not people | Your own keypoints: a few easily recognisable points, plus PnP with OpenCV |

With `transformers` a top-down system has two passes. The boxes of the people come from the detector you prefer, in the format x, y, width, height:

```python
import torch
from PIL import Image
from transformers import AutoProcessor, VitPoseForPoseEstimation

name = "usyd-community/vitpose-base-simple"
processor = AutoProcessor.from_pretrained(name)
model = VitPoseForPoseEstimation.from_pretrained(name, device_map="auto")

photo = Image.open("squat.jpg")
people = [[120.0, 40.0, 210.0, 480.0]]                   # from your detector: x, y, width, height
inputs = processor(photo, boxes=[people], return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model(**inputs)
for person in processor.post_process_pose_estimation(out, boxes=[people])[0]:
    print(person["keypoints"], person["scores"])         # 17 points and how sure it is of each
```

### How sure it is of each point

Each keypoint comes with a score. If an ankle is hidden by a table, the network puts it somewhere anyway, with a low score. **Do not compute angles with uncertain points**: better to say "I don't know" for a few frames than to give wrong advice to someone training. A simple rule: if even one of the three points is below 0.3, skip the frame.

### Two dimensions are not always enough

The angle you measured is the one **in the photo**. If the person is sideways to the camera, it matches the real one. If they are at three quarters, a knee bent at 90 degrees can look like 130. You have three options: ask them to stand in profile and check that they do, use a model that gives the points in 3D, or use two cameras.

### A case, from start to finish

An app for knee rehabilitation. The case is made up, the steps are the typical ones.

1. **First question: which number does the physiotherapist need?** The maximum bending angle, with an error below 5 degrees, and the number of repetitions.
2. **The reference.** Ten people do the exercise with a goniometer on the knee. It is the truth to compare with, and no public dataset can replace it.
3. **First result with a ready-made model:** an error of 11 degrees. The photos show why: half the people are at three quarters.
4. **The remedy is not a larger model.** The app shows an outline and asks people to stand in profile. The error drops to 6.
5. **The median and the rule on certainty** take it to 4. Repetitions are right in 58 sets out of 60.
6. **When it does not know, it says so.** With loose trousers or little light the app asks to repeat, instead of making things up.

### Privacy

A skeleton looks anonymous, but the way of walking can make a person recognisable, and health data are specially protected. When you can, process on the device, keep the angles and not the video, and explain what they are for.

## Where it breaks

- **Mirroring the photo and forgetting the names.** If you do data augmentation with mirroring, the left knee becomes the right one: you must swap the labels too. It is the most common mistake of all.
- **A different order of points.** Two datasets can number the joints differently. Always draw the skeleton on the first photo before training.
- **Crop too tight.** In a top-down system, if the box cuts off a hand the network cannot find it. Widen the boxes by 20-25%.
- **Going back to the wrong coordinates.** The map is smaller than the photo and the crop has its own origin. Forgetting one of the two transformations shifts everything by a few pixels.
- **Hidden points treated as wrong.** In datasets a point can be visible, hidden or absent. Absent ones must not enter the loss.
- **Filters that look ahead.** The centred median also uses future frames. Live, it introduces a delay of 3 frames: decide whether that is fine.

## Key terms

| Term | What it means |
|---|---|
| Pose estimation | Finding the position of the parts of a person or an object |
| Keypoint | A point to find, for example the knee |
| Heatmap | An image that is bright where the network sees that point |
| Top-down | First the people, then the pose of each |
| Bottom-up | First all the points, then they are connected |
| One-stage | Box and keypoints in a single pass |
| OKS | A mark from 0 to 1 that accounts for size and type of point |
| Hysteresis | Using two different thresholds to switch on and off |
| Median | The value in the middle, after sorting the numbers |
| PnP | Working out position and rotation of an object from its points in the photo |

## Exercise: Count repetitions even when a point disappears

An app counts squats from the points found by a network. But every now and then the ankle ends up behind a chair, and the point is not reliable. The count must not go crazy.

- **`angle`** computes the angle at `b`, in degrees, between the arrow going to `a` and the one going to `c`. *Hint: dot product divided by the two lengths, then `np.arccos`. Use `np.clip` first.*
- **`knee_angles`** gives one angle per frame, or `nan` if even one of the three points has a score below `limit`. *Hint: `np.nan` means "I don't know", and is more honest than a made-up number.*
- **`count_reps`** counts repetitions with two thresholds: go below `low`, then come back above `high`. `nan` frames are skipped, without losing count. *Hint: remember in a variable whether you are "down". A comparison with `nan` is always false.*
- **`oks`** gives a person a mark from 0 to 1. Points not visible in the truth do not count. *Hint: compute the mark of all the points, then average only the visible ones.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 29
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Hip in (0, 0), knee in (0, 3), ankle in (3, 3). What is the knee angle? *Hint: draw the two arrows that start from the knee.*
2. **Wider spots.** Try `spread` at 0.7 and at 3. What happens to the error before and after `refine`? *Hint: a spot that is too narrow is hard to learn, one that is too wide is imprecise.*
3. **Less data.** Train the two networks with 300 photos. Which of the two gets worse the most? *Hint: just give `train` a part of `X`.*
4. **Half a squat.** Add to the simulation a descent that stops at 120 degrees. Does the counter ignore it? And if you wanted to flag it as "not enough"? *Hint: you need a third threshold and one more counter.*

**Done when** you have a program that counts the repetitions of an exercise of your choice on ten videos you filmed, with at most one wrong repetition, and that warns you when the joints cannot be seen well.

## Check your understanding

**1. Why do pose networks usually draw one map per joint, instead of giving x and y directly?**

- **A.** Because maps take less memory
- **B.** Because "where is it bright?" is an easier question for a convolutional network
- **C.** Because x and y cannot be computed

<details>
<summary>Answer</summary>

**B.** Each point of the map looks at its own area and answers there. In the lesson the average error drops from 3.2 to 1.2 pixels.

</details>

**2. The network is off by 8 pixels. When is it more serious?**

- **A.** On the eye of a far person
- **B.** On the hip of a close person
- **C.** It is the same

<details>
<summary>Answer</summary>

**A.** If the person is small, 8 pixels are half a body, and an eye can be located much more precisely than a hip. OKS takes both into account.

</details>

**3. You count squats with a single threshold at 110 degrees and find 15 instead of 5. Why?**

- **A.** The threshold is too low
- **B.** The person is too fast
- **C.** Near the threshold the angle shakes and crosses it several times

<details>
<summary>Answer</summary>

**C.** Every tremble looks like a new squat. With two thresholds far apart, trembling is no longer enough to cross them both.

</details>

**4. In a crowded scene with 40 people, a top-down system:**

- **A.** Slows down, because it processes one person at a time
- **B.** Goes faster
- **C.** Cannot work

<details>
<summary>Answer</summary>

**A.** It first finds the people, then estimates the pose of each: 40 people, 40 passes. A one-stage system does everything in one.

</details>

**5. What do you need to know how a box is turned in space, starting from a photo?**

- **A.** Only its bounding box
- **B.** Two cameras
- **C.** Its measurements, the position of its corners in the photo and the camera data

<details>
<summary>Answer</summary>

**C.** You look for the position in which the box, seen by that camera, would fall exactly on those corners. It is called PnP.

</details>

## Go deeper

- [RTMPose: Real-Time Multi-Person Pose Estimation](https://arxiv.org/abs/2303.07399)
- [ViTPose in transformers](https://huggingface.co/docs/transformers/model_doc/vitpose)
- [COCO keypoints: evaluation and OKS](https://cocodataset.org/#keypoints-eval)

---

[← 28. Finding defects with few defective photos](../../04-detection-segmentation-and-tracking/28-visual-anomaly/README.md) &nbsp;·&nbsp; [30. Understanding video: recognising actions over time →](../30-video-understanding/README.md)
