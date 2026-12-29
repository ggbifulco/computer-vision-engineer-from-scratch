[Computer Vision Engineer from scratch](../../../README.md) / [Pose, 3D and actions](../README.md)

# Depth and point clouds: seeing in three dimensions

A photo does not say how far away an object is. You work out distance from two photos, turn pixels into points in space and measure in litres the boxes of a warehouse.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-pose-3d-and-actions/29-depth-3d/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/depth-3d)

## Why you need it

A courier wants to know how much space the parcels on the belt take up. Volume decides the price and which van they go in. Today someone measures them with a tape.

You have a photo and a detector. The box says the parcel is 200 pixels tall. But how many centimetres are 200 pixels? It depends on how far it is, and **a photo does not tell you**: when the scene becomes a flat image, the third dimension is lost.

![The same photo: a real car far away or a toy one close up](figures/toy.en.svg)

*The two cars take up the same pixels. From the photo alone you cannot know which one it is.*

In this lesson you get it back in three ways: with two cameras, with a scanner, and with a single photo plus a model. Then you work with what you obtain, the **point cloud**: you find the floor, separate the boxes and compute their volume with an error of a few litres.

## How it works

### Two eyes

Hold a finger in front of your nose and close one eye at a time: the finger jumps from side to side. A distant building does not. The brain uses this difference to work out distances.

![The closer an object is, the more it moves between the two eyes](figures/eyes.en.svg)

*The dashed outlines are the positions seen by the left eye.*

The shift in pixels is called **disparity**. With two parallel cameras the distance is:

$$Z = \frac{f \cdot B}{d}$$

- $f$ is the focal length in pixels, which you know from calibration;
- $B$ (*baseline*) is the distance between the two cameras, in metres;
- $d$ is the disparity, in pixels;
- $Z$ is the distance of the object, in metres.

A sum by hand: $f = 300$, $B = 0.10$, $d = 20$. It gives $30 / 20 = 1.5$ metres.

### Why far away is less precise

If you get the disparity wrong by one pixel, from 20 to 19, the distance goes from 1.50 to 1.58 m: 8 centimetres. At 10 metres the disparity is 3 pixels. Getting it wrong by one means reading 15 metres instead of 10. **The error grows with the square of the distance.** To see far you need cameras further apart or with more pixels.

### Other ways of measuring

| Sensor | How it works | Strengths | Limits |
|---|---|---|---|
| Stereo | Two cameras | Cheap, works in sunlight | Struggles on smooth walls and in the dark |
| Structured light | Projects an invisible pattern and watches how it bends | Precise up close | Sunlight blinds it |
| Time of flight | Measures how long light takes to come back | Works in the dark too | Confused by mirrors and black surfaces |
| LiDAR | A laser that spins or scans | Precise up to tens of metres and beyond | Costs more, sparse points |
| A single camera | A model that has seen millions of photos | No extra hardware | The scale can be wrong |

### The point cloud

If you know the distance of every pixel, you can go backwards through the projection you studied in the lesson on camera geometry. Pixel $(u, v)$ with distance $Z$ becomes a point in space:

$$X = \frac{(u - c_x)\, Z}{f}, \qquad Y = \frac{(v - c_y)\, Z}{f}$$

$c_x$ and $c_y$ are the centre of the image. Doing it for all the pixels gives a list of points with three coordinates in metres. It is a **point cloud**, and a LiDAR produces it directly.

It is strange data compared with an image: there is no grid, the points have no order and the density changes with distance. A normal convolution cannot be applied to it. In return, the measurements are real: a box is 60 cm wide both at one metre and at five.

## Build it

### Step 1: a scene we know everything about

A wall 2 metres away and two boxes in front of it, at 1.2 and 1.5. For each pixel we know the true distance, so the shift as well.

```python
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
rng = np.random.default_rng(0)

f, BASE, H, W = 300, 0.10, 120, 160          # focal length in pixels, eyes 10 cm apart
cx, cy = W / 2, H / 2
v, u = np.mgrid[:H, :W]                                          # row and column of each pixel

def scene():
    """A wall 2 m away with two boxes in front of it: the true depth of each pixel"""
    z = np.full((H, W), 2.0)
    z[40:90, 25:65] = 1.2
    z[60:105, 95:140] = 1.5
    return z

z = scene()
shift = f * BASE / z                                             # how much each pixel moves
print("shift between the two eyes:", {float(d): round(f * BASE / d, 1) for d in (1.2, 1.5, 2.0)})
```
```text
shift between the two eyes: {1.2: 25.0, 1.5: 20.0, 2.0: 15.0}
```

### Step 2: finding depth again from two photos

We paint the scene with a texture full of details and build the two photos. Then `match` does the real job: for each pixel it tries 31 shifts and keeps the one in which the two little squares look most alike. It is called **block matching**.

```python
paint = ndimage.gaussian_filter(rng.normal(0, 1, (H, W + 40)), 0.8)      # full of small details
left = paint[:, 20:20 + W]
right = np.zeros((H, W))
for d in np.unique(shift):                                  # far things first, near ones on top
    r, c = np.nonzero(shift == d)
    to = np.round(c - d).astype(int); ok = to >= 0
    right[r[ok], to[ok]] = left[r[ok], c[ok]]
right += rng.normal(0, 0.03, (H, W))

def match(left, right, window=7, top=32):
    """For each pixel try every shift: keep the one where the two little squares look alike"""
    costs = np.full((top, H, W), np.inf)
    for d in range(1, top):
        costs[d, :, d:] = ndimage.uniform_filter(abs(left[:, d:] - right[:, :W - d]), window)
    return costs.argmin(0)

for window in (1, 7, 21):
    found = f * BASE / np.maximum(match(left, right, window), 1)
    print(f"window {window:>2}: pixels within 5 cm {(abs(found - z)[:, 30:] < 0.05).mean():.0%}")
```
```text
window  1: pixels within 5 cm 44%
window  7: pixels within 5 cm 98%
window 21: pixels within 5 cm 97%
```

![Comparing single pixels is confusing, a small square much less](figures/match.en.svg)

*On the right the two boxes can be seen well, even though in the starting photo they are invisible.*

A single pixel has too many lookalikes: right in 44% of cases. A 7 × 7 square is almost unique: 98%. With 21 × 21 it gets a little worse, because near the edges the square takes in both the box and the wall. The black strip on the left of each box is something else: they are points that one eye sees and the other does not, because the box covers them.

### Step 3: from pixels to metres

`cloud` applies the two formulas to the whole depth map. The first box takes up 40 × 50 pixels. Now we know it is 16 × 20 centimetres.

```python
def cloud(z):
    """Each pixel with its depth becomes a point: metres right, down and forward"""
    return np.stack([(u - cx) * z / f, (v - cy) * z / f, z], -1).reshape(-1, 3)

points = cloud(z)
print(points.shape, "| first point:", points[0].round(2))
box = points[(points[:, 2] < 1.3)]
print("first box, metres wide and tall:", np.ptp(box, axis=0)[:2].round(2))
```
```text
(19200, 3) | first point: [-0.53 -0.4   2.  ]
first box, metres wide and tall: [0.16 0.2 ]
```

### Step 4: finding the floor

Let us move to the warehouse. A scanner mounted high up, tilted, sees a floor and three boxes: 8,700 points. First thing to do: work out where the floor is, because heights are measured from there.

Finding the plane that passes through the middle of *all* the points is no good, the boxes would pull it up. **RANSAC** reasons like this: pick three points at random, compute their plane, count how many other points lie on it. Repeat 200 times and keep the one with most votes.

```python
def warehouse(n=6000):
    """A floor seen by a tilted scanner, with three boxes on it: position and three sizes"""
    floor = np.c_[rng.uniform(-2, 2, n), rng.uniform(1, 5, n), np.zeros(n)]
    out = [floor]
    for x, y, w, d, h in BOXES:
        top = np.c_[rng.uniform(x, x + w, 500), rng.uniform(y, y + d, 500), np.full(500, h)]
        side = np.c_[rng.uniform(x, x + w, 400), np.full(400, y), rng.uniform(0, h, 400)]
        out += [top, side]
    p = np.concatenate(out) + rng.normal(0, 0.008, (n + 900 * len(BOXES), 3))
    a = np.radians(25)                                           # the scanner looks down
    turn = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
    return p @ turn.T

BOXES = [(-1.5, 2, 0.6, 0.4, 0.5), (0, 2.5, 0.8, 0.6, 0.3), (1, 3.5, 0.4, 0.4, 0.9)]

def plane(points, tolerance=0.02, tries=200):
    """RANSAC: the plane that touches the most points. Returns direction, distance, who is on it"""
    best = None
    for _ in range(tries):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        up = np.cross(b - a, c - a); up /= np.linalg.norm(up)
        on = abs((points - a) @ up) < tolerance
        if best is None or on.sum() > best[2].sum(): best = up * np.sign(up[2]), a, on
    return best

P = warehouse()
up, a, floor = plane(P)
print(f"{len(P)} points, {floor.sum()} on the floor")
print(f"the scanner is tilted by {np.degrees(np.arccos(up[2])):.1f} degrees")
```
```text
8700 points, 5969 on the floor
the scanner is tilted by 25.0 degrees
```

![The plane that touches the most points is the floor](figures/ransac.en.svg)

*The scene seen from the side, as it came out of the scanner. The floor looks sloping because it is the scanner that is tilted.*

It also found the tilt of the scanner, exactly 25 degrees. Nobody had told it.

Why are 200 attempts enough? About two points in three are on the floor. The probability of picking three right ones is $0.69^3 \approx 0.33$. Getting all 200 attempts wrong is practically impossible.

### Step 5: separating and measuring the boxes

With the floor removed, three groups of points are left. `groups` joins points less than 15 cm from each other, from neighbour to neighbour. It is the idea of a widely used method, called **DBSCAN**. `cKDTree` is an index that finds neighbours without comparing everything with everything. Then each group is measured along the two directions of the floor and in height.

```python
def groups(p, near=0.15):
    """Points closer than `near` belong to the same object"""
    label, tree, n = np.full(len(p), -1), cKDTree(p), 0
    for i in range(len(p)):
        if label[i] >= 0: continue
        todo, label[i] = [i], n
        while todo:
            new = [j for j in tree.query_ball_point(p[todo.pop()], near) if label[j] < 0]
            label[new] = n; todo += new
        n += 1
    return label

height = (P - a) @ up
above = height > 0.04
flat = P - np.outer(height, up)                                  # each point, moved to the floor
right_ = np.cross([0, 1, 0], up); right_ /= np.linalg.norm(right_)
ahead = np.cross(up, right_)
label = groups(P[above])
for k in range(label.max() + 1):
    mine = np.flatnonzero(above)[label == k]
    if len(mine) < 50: continue                                  # a few stray points
    size = lambda t: np.subtract(*np.percentile(t, [99, 1]))     # ignore the last few points
    w, d = size(flat[mine] @ right_), size(flat[mine] @ ahead)
    h = np.percentile(height[mine], 95)
    print(f"box {k}: {w:.2f} x {d:.2f} x {h:.2f} m = {1000 * w * d * h:.0f} litres")
print("true volumes:", [round(1000 * w * d * h) for _, _, w, d, h in BOXES])
```
```text
box 0: 0.59 x 0.41 x 0.51 m = 124 litres
box 1: 0.79 x 0.60 x 0.31 m = 147 litres
box 2: 0.40 x 0.40 x 0.91 m = 147 litres
true volumes: [120, 144, 144]
```

![With the floor removed, the points left are the boxes](figures/warehouse.en.svg)

*One colour per group. The scanner sees only the front and top faces, but they are enough for the volume.*

124, 147 and 147 litres against 120, 144 and 144: errors of 2-3%. Note the percentiles instead of minimum and maximum: one wrong point half a metre up would be enough to double the volume. Here all the boxes are aligned with the axes. If they were turned, you would first have to find their direction, for example with PCA.

### Step 6: joining two scans

A single scanner sees half the scene. If you do two from different positions, you must work out how to overlay them: a rotation plus a shift. If you knew which point corresponds to which, `align` would give the answer with an SVD. But you do not.

**ICP** (*Iterative Closest Point*) pretends that the match is the nearest point, aligns, and starts again. At each round the pairs are a little more right.

```python
def align(a, b):
    """The rotation and the shift that bring a onto b, when we know who corresponds to whom"""
    A, B = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - A).T @ (b - B))
    flip = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])   # a rotation, not a mirror
    R = Vt.T @ flip @ U.T
    return R, B - R @ A

def icp(a, b, rounds=30):
    """Nobody tells us who corresponds to whom: take the nearest, align, repeat"""
    tree, moved, story = cKDTree(b), a.copy(), []
    for _ in range(rounds):
        d, near = tree.query(moved)
        story.append(d.mean())
        R, t = align(moved, b[near])
        moved = moved @ R.T + t
    return moved, story

def turned(p, degrees, shift):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return p @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + shift

first, second = P[above][::2], P[above][1::2]                    # two scans, different points
for degrees in (10, 120):
    start = turned(first, degrees, [0.1, 0.05, 0])
    moved, story = icp(start, second)
    off = lambda p: 100 * np.linalg.norm(p - first, axis=1).mean()
    print(f"turned by {degrees:>3} degrees: from {off(start):.0f} cm to {off(moved):.1f} cm off")
```
```text
turned by  10 degrees: from 42 cm to 1.8 cm off
turned by 120 degrees: from 498 cm to 233.2 cm off
```

![Starting close it lines up, starting far it gets lost](figures/icp.en.svg)

*In light blue the still scan, in orange the one to move. Seen from above.*

From a 10-degree difference it reaches 1.8 cm. From 120 degrees it stops in a position that looks good to it and is wrong by more than two metres. ICP **refines**, it does not search: someone else must give it the starting point.

### Step 7: a single photo, and twenty measurements

Many models that use a single image give a **relative** depth: they know who is in front of whom, but not the metres. Let us simulate one, with the right order and a made-up scale. Then we measure 20 points with a laser and look for just two numbers, `k` and `b`, that bring everything back to metres.

```python
true = z.ravel()
guess = 1 / (0.35 / true + 0.1) + rng.normal(0, 0.01, true.size) # right order, wrong metres
known = rng.choice(true.size, 20, replace=False)                 # 20 points measured with a laser
A = np.c_[1 / guess[known], np.ones(20)]
k, b = np.linalg.lstsq(A, 1 / true[known], rcond=None)[0]
fixed = 1 / (k / guess + b)
i, j = rng.integers(0, true.size, (2, 5000)); different = true[i] != true[j]
same = ((guess[i] < guess[j]) == (true[i] < true[j]))[different]
print(f"which one is nearer? right {same.mean():.0%} of the times")
print(f"error as it is {abs(guess - true).mean():.2f} m,",
      f"after 20 measurements {100 * abs(fixed - true).mean():.1f} cm")
```
```text
which one is nearer? right 100% of the times
error as it is 1.59 m, after 20 measurements 0.7 cm
```

From 1.59 metres to 0.7 centimetres of error, with twenty measurements. In reality the relation is not so clean and the final error is larger, but the procedure is this one. The sum is done on $1/Z$ and not on $Z$, because that is what these models usually estimate.

Run it: `python learn.py run 29`.

## In production

### The tools

**Open3D** already contains almost everything you wrote: file reading, RANSAC, clustering and ICP.

```python
import open3d as o3d

cloud = o3d.io.read_point_cloud("warehouse.ply")
cloud = cloud.voxel_down_sample(voxel_size=0.02)         # one point every 2 cm
plane, on_floor = cloud.segment_plane(distance_threshold=0.02, ransac_n=3, num_iterations=1000)
objects = cloud.select_by_index(on_floor, invert=True)
labels = objects.cluster_dbscan(eps=0.15, min_points=20)
```

`voxel_down_sample` divides space into small cubes and keeps one point for each. Always do it at the start: a real scan has millions of points, and nearby areas have many more than needed.

### Depth from a single photo

With `transformers` a few lines are enough:

```python
from PIL import Image
from transformers import pipeline

depth = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")
depth(Image.open("room.jpg"))["depth"].save("room_depth.png")    # bright = near
```

Before choosing one, three questions:

- **relative or metric?** The one above is relative. Metric models give metres, but they need the right focal length. Depth Anything 3, for example, asks you to multiply the result by the focal length;
- **what licence does it have?** Within the same family the small versions can be free and the large ones forbidden for commercial use. Read the card of the exact model you use;
- **how wrong is it on your photos?** Measure twenty real distances with a tape. The models are good at rooms and streets, less so at a bin of bolts.

### Networks for points

If you must recognise objects directly in the cloud, you need networks made on purpose:

- **PointNet**: it processes each point on its own, then takes the maximum over all of them. The maximum does not depend on the order, and so the problem of unordered points is solved;
- **voxels**: space is divided into small cubes and 3D convolutions are used, which skip the empty cubes;
- **bird's-eye view**: everything is projected onto the floor and a normal image detector is used. It is the simplest solution, widely used in self-driving and in warehouses.

### Many photos, one 3D model

With dozens of photos of the same object you can rebuild it. The classic method is called **structure from motion**: it finds the same points in several photos and computes together their position and that of the cameras. Programs such as COLMAP have done it for years. Recent models such as VGGT and Depth Anything 3 get there in a single pass. **Gaussian splatting**, instead, represents the scene with millions of coloured spots: it is excellent for showing it from new points of view, less so for measuring it.

### A case, from start to finish

The courier's parcels. The case and the numbers are made up, the choices are the typical ones.

1. **The goal:** volume with an error below 5%, one parcel every two seconds.
2. **The sensor:** a time-of-flight depth camera 1.5 metres above the belt. A single-photo model would cost less, but for a measurement that decides the price it is not enough.
3. **Calibration:** with the belt empty the plane is found once, and checked again every morning. If it moved by more than half a centimetre, a warning goes off.
4. **The first trial:** a 3% error on cardboard boxes, 30% on those wrapped in black plastic, which absorbs light.
5. **The remedy:** when too many points are missing, the parcel goes to manual measurement. They are 4%.
6. **The check:** three sample boxes, of known size, go along the belt at the start of every shift.

## Where it breaks

- **Millimetres mistaken for metres.** Many cameras save depth in whole millimetres. If your boxes are 300 metres tall, this is why.
- **Zero means "I don't know".** Pixels without a measurement are 0, not "very close". If you do not remove them, a clump of points appears on the camera.
- **Colour and depth not aligned.** They are two different sensors, in two different positions. Before using a box from the photo on the depth map, align them with the calibration.
- **Resizing the photo without resizing the focal length.** Half the image, half of $f$, $c_x$ and $c_y$. Otherwise all the measurements are off by a factor of two.
- **Averages on the edges.** Shrinking a depth map with interpolation creates points halfway between box and wall, where there is nothing. Use the nearest neighbour.
- **Trusting the ICP score.** It says how close the points are, not whether the position is right. In the 120-degree example it had stopped with confidence.

## Key terms

| Term | What it means |
|---|---|
| Disparity | How many pixels a point moves between the two photos |
| Baseline | The distance between the two cameras |
| Block matching | Looking for the same little square in the other photo |
| Depth map | An image in which every pixel is a distance |
| Point cloud | A list of points with three coordinates |
| LiDAR | A sensor that measures distances with a laser |
| RANSAC | Trying many hypotheses from a few random points and keeping the most voted |
| ICP | Aligning two scans using the nearest points each time |
| Relative depth | Knowing who is in front, without metres |
| Voxel | A small cube of space, the 3D equivalent of the pixel |

## Exercise: Measure a box from a depth map

A camera looks down on a table with a box on it. For each pixel it gives a distance in **millimetres**, and 0 where it could not measure. Find the height of the box.

- **`to_depth`** turns disparity into metres with $Z = fB/d$. Where disparity is zero or negative it puts `nan`. *Hint: prepare an array full of `nan` and fill only the valid pixels.*
- **`to_points`** turns the map into points in metres, skipping the zeros. *Hint: `np.mgrid` gives row and column of each pixel. Divide by 1,000 only once, at the start.*
- **`find_plane`** finds with RANSAC the plane that touches the most points. *Hint: three random points, cross product of two differences, distance of all the others. If the three points are in a row the vector has zero length: skip the attempt.*
- **`box_height`** gives the height of the box above the plane. *Hint: use the median of the distances of the points off the plane, not the maximum: one wrong pixel must not decide.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 29
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Focal length 600 pixels, cameras 12 cm apart, disparity of 24 pixels. How far is the object? And if the true disparity were 23? *Hint: use $Z = fB/d$ twice.*
2. **Smooth wall.** Replace the texture with an almost uniform one, blurring it with `sigma=15`. How much does the percentage of right pixels drop? *Hint: it is the white wall case.*
3. **A turned box.** Rotate a box by 30 degrees on the floor. How wrong does the volume become? Correct it by finding the direction with PCA. *Hint: apply PCA to the two floor coordinates only.*
4. **Few points on the floor.** Reduce the floor to 1,000 points. Does RANSAC still find the right plane? How many attempts are needed? *Hint: look at the probability of picking three good points.*

**Done when** you measure the volume of ten boxes in your home with a phone or a depth camera, compare with a tape and report the average error and the worst case, explaining what it depends on.

## Check your understanding

**1. Two cameras 10 cm apart see an object shifted by 20 pixels. If the shift were 10 pixels, the object would be:**

- **A.** Twice as far
- **B.** Twice as close
- **C.** At the same distance

<details>
<summary>Answer</summary>

**A.** Distance and shift are inversely proportional: half the shift, twice the distance.

</details>

**2. Stereo vision does not work on a white wall. Why?**

- **A.** Because it reflects too much light
- **B.** Because it is too far
- **C.** Because every little square looks like its neighbours and you cannot tell which matches which

<details>
<summary>Answer</summary>

**C.** To measure the shift you must recognise the same point in the two photos. Without details it is impossible.

</details>

**3. What is RANSAC for?**

- **A.** To make the network faster
- **B.** To find a plane even if many points do not belong to it
- **C.** To join two photos

<details>
<summary>Answer</summary>

**B.** It tries many random planes and keeps the one that touches most points. The boxes do not disturb it.

</details>

**4. A model that uses a single photo says the chair is nearer than the table. Can you use it to measure a room?**

- **A.** Yes, it always gives metres
- **B.** Not on its own: often the order is right but the scale is not
- **C.** No, it is useless

<details>
<summary>Answer</summary>

**B.** You need a few real measurements to find the scale, or a metric model checked with your camera.

</details>

**5. ICP starts from two scans rotated by 120 degrees and stops in the wrong position. What is missing?**

- **A.** A rough starting position close to the right one
- **B.** More points
- **C.** More rounds

<details>
<summary>Answer</summary>

**A.** ICP takes the nearest point as the match. If the start is very wrong, the nearest ones are the wrong ones.

</details>

## Go deeper

- [Open3D: Point cloud tutorial](https://www.open3d.org/docs/release/tutorial/geometry/pointcloud.html)
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)
- [PointNet: Deep Learning on Point Sets](https://arxiv.org/abs/1612.00593)

---

[← 28. Pose estimation: from joints to angles](../28-pose-estimation/README.md) &nbsp;·&nbsp; [30. Understanding video: recognising actions over time →](../30-video-understanding/README.md)
