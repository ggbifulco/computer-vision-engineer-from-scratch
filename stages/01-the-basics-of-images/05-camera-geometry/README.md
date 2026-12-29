[Computer Vision Engineer from scratch](../../../README.md) / [The basics of images](../README.md)

# Camera geometry: from pixels to metres

A camera above a road sees a car move by 51 pixels. How many kilometres per hour was it doing? You learn how the world ends up in an image, and how to go back with four measured points.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 160 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/05-camera-geometry/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/camera-geometry)

## Why you need it

A town installs a camera above a road. A model finds the cars and says where they are in the image: in the first frame this one is at pixel (665, 157), half a second later at pixel (673, 207). It moved by 51 pixels.

So what? Nobody wants to know how many pixels per second a car does. The question is whether it was doing 40 or 90 kilometres per hour.

To answer you need geometry: understanding how a point of the world ends up in a pixel, and travelling the road backwards. No neural network can replace it entirely, and the good news is that often **four points measured with a tape** and a system of equations are enough.

The same ideas are needed wherever a machine has to measure by looking:

- a robot that picks up an object must know where it is, in centimetres;
- an app that scans documents straightens the photo of a sheet;
- in sport, the offside graphics are drawn on the pitch and not on the screen;
- a car with two cameras estimates the distance of the one in front.

In this lesson you build a virtual camera and use it to measure speed.

## How it works

### How an image is born

Imagine a box with a tiny hole on one side and a screen on the other. The light from each point of the world goes through the hole and hits the screen at one precise point. It is the **pinhole** model, and it describes almost every camera well.

![The same person, twice as far away, is half as tall in the image](figures/pinhole.en.svg)

*We draw the image in front of the lens instead of behind it: the sums are the same, but it is not upside down.*

The two triangles, the small one up to the image and the large one up to the person, have the same shape. So their sides are in proportion:

$$\frac{\text{height in the image}}{f} = \frac{\text{real height}}{Z}$$

- $Z$ is the distance of the person;
- $f$ is the **focal length**, the distance between the hole and the image. A zoom has a large $f$, a wide-angle lens a small one. We measure it in pixels, so the result is already in pixels.

With $f = 1000$, a person 1.8 m tall at 10 m takes up $1000 \times 1.8 / 10 = 180$ pixels. At 20 m they take up 90.

All of **perspective** lies in that division by $Z$. It is why railway tracks seem to meet: the distance between them stays the same, but it is divided by a larger and larger number.

### What gets lost

A doll 18 cm tall at 1 metre takes up 180 pixels, exactly like the person at 10 metres. The image cannot tell them apart. When the world passes onto the screen distance disappears, and only the direction of each point is left.

Keep this in mind every time someone asks "how far away is it?" with a single photo. One more piece of information is needed:

- a **known size**: I know people are about 1.7 m tall;
- a **known plane**: I know cars are on the road;
- a **second view**: another camera, moved to the side.

In this lesson we use the second and the third.

### The camera matrix

A point has three coordinates as seen by the camera: $X$ to the right, $Y$ downwards, $Z$ forwards. Its pixel is:

$$u = f\,\frac{X}{Z} + c_x \qquad v = f\,\frac{Y}{Z} + c_y$$

$(c_x, c_y)$ is the centre of the image, because pixels are counted from the top left corner and not from the centre. It can be written as a matrix, the **intrinsic matrix**:

$$K = \begin{bmatrix} f & 0 & c_x \\ 0 & f & c_y \\ 0 & 0 & 1 \end{bmatrix}$$

You multiply $K$ by $(X, Y, Z)$, get three numbers and divide the first two by the third. That division at the end is perspective, and you will find it in every formula of the lesson.

$K$ depends only on the camera. Then there is *where* it is and *how* it is turned: a **rotation** $R$ and a shift $t$. They are called **extrinsic parameters**, and they change if someone bumps into the pole.

### The plane: four points are enough

The cars are all on the tarmac, which is (nearly) a plane. If we stick to that plane, each pixel corresponds to **a single** point of the road, and you can go both ways with a 3 × 3 matrix, the **homography** $H$:

$$\begin{bmatrix} a \\ b \\ c \end{bmatrix} = H \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} \qquad x = \frac{a}{c} \quad z = \frac{b}{c}$$

You go in with a pixel $(u, v)$ and come out with metres: $x$ sideways and $z$ forwards.

![A trapezium in the image is a rectangle on the road](figures/road.en.svg)

*The four green points were measured with a tape. From there on we can straighten everything.*

How do you find $H$? It has 9 numbers, but one can be fixed at 1, because multiplying them all by 2 does not change the ratios. That leaves 8. Each known point gives two equations, one for $x$ and one for $z$. So:

$$4 \text{ points} \times 2 \text{ equations} = 8 \text{ equations for } 8 \text{ unknowns}$$

It is a linear system like those you already know how to solve. The only condition is that no three of the four points are in a row.

### The metres inside a pixel

Near the camera a pixel covers a centimetre of road. Far away it covers more and more.

![How much road is inside one pixel](figures/ruler.en.svg)

*At 80 metres, being off by one pixel means being off by a metre.*

This chart should be drawn before promising any measurement. It tells you how far you can trust it.

### When some points are wrong

With more than four points the result is steadier, because small errors balance out. But if a point is plainly wrong, for example because you mixed up two stripes, nothing balances out.

![A few wrong points are enough to drag the line away](figures/ransac.en.svg)

*The same idea with a straight line, which is easier to draw than a homography.*

**RANSAC** turns the reasoning upside down. Instead of pleasing everyone:

1. it picks at random the smallest number of points needed, here four;
2. it computes the solution with those;
3. it counts how many other points agree, that is fall nearby;
4. it repeats a few hundred times and keeps the solution with the most support.

The right points all tell the same story. The wrong ones each tell their own, and never collect many votes.

How many tries are needed? If 20% of the points are wrong, the probability of picking four good ones is about $0.8^4 \approx 0.41$. With ten tries it is almost impossible never to find any: $0.59^{10} \approx 0.005$, once in two hundred.

### Lenses are not holes

Real lenses, above all the wide-angle ones of surveillance cameras, bend lines.

![A wide-angle lens bends lines towards the centre](figures/lens.en.svg)

*In the middle you hardly notice, at the borders you do.*

It is described with a few numbers. With just one, $k$, and with $r$ the distance from the centre:

$$r' = r\,(1 + k\,r^2)$$

If $k$ is negative the far points are pulled towards the centre. A homography turns straight lines into straight lines, so it cannot correct this curve: it has to be removed first.

### Two eyes

Close one eye, then the other: the finger in front of your nose jumps, the mountain in the background does not.

![The nearer point moves more between one view and the other](figures/stereo.en.svg)

*Two cameras side by side. The white bars are the two images.*

The shift of a point between the two images is called **disparity**, $d$. With the cameras at a distance $B$ from each other:

$$Z = \frac{f\,B}{d}$$

A large shift means near, a small one means far. It is the principle of **stereo vision**, used on robots, drones and cars.

## Build it

### Step 1: the division that makes perspective

Let's start from the simplest formula.

```python
import numpy as np
rng = np.random.default_rng(0)

f = 1000                                               # focal length, in pixels
for z in (5, 10, 20, 40):
    print(f"a person 1.8 m tall at {z:>2} m is {f * 1.8 / z:.0f} pixels tall")
print("a doll 0.18 m tall at 1 m:", round(f * 0.18 / 1), "pixels")
```
```text
a person 1.8 m tall at  5 m is 360 pixels tall
a person 1.8 m tall at 10 m is 180 pixels tall
a person 1.8 m tall at 20 m is 90 pixels tall
a person 1.8 m tall at 40 m is 45 pixels tall
a doll 0.18 m tall at 1 m: 180 pixels
```

Each time the distance doubles the height halves. And the doll cannot be told apart from the person at 10 metres.

### Step 2: a camera above the road

We mount the camera 6 metres up, tilted down by 20 degrees. `R` is the rotation matrix you know from linear algebra, in its 3D version: the first row stays put because we turn around the horizontal axis. `project` rotates the points, multiplies by `K` and divides.

```python
K = np.array([[1000, 0, 640], [0, 1000, 360], [0, 0, 1.0]])      # the camera
a = np.deg2rad(20)                                     # looking down by 20 degrees
R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
HEIGHT = 6.0                                           # metres above the road

def project(world):
    """World points (x right, y down, z forward), in metres -> pixels"""
    p = np.asarray(world, float) @ R.T @ K.T
    return p[:, :2] / p[:, 2:]                         # the division that makes perspective

def on_road(x, z):
    return np.c_[x, np.full(len(x), HEIGHT), z]

for z in (10, 20, 40):
    left, right = project(on_road(np.array([-1.75, 1.75]), np.array([z, z])))
    print(f"at {z} m the lane is {right[0] - left[0]:.0f} pixels wide, on row {left[1]:.0f}")
```
```text
at 10 m the lane is 306 pixels wide, on row 554
at 20 m the lane is 168 pixels wide, on row 302
at 40 m the lane is 88 pixels wide, on row 157
```

The lane is 3.5 metres wide everywhere, but in the image it goes from 306 to 88 pixels. And the further away it is, the higher up it is.

### Step 3: the homography from four points

Now let's pretend we know nothing about `K` and `R`, as really happens. We only have four marks on the tarmac, measured with a tape, and their pixels.

The two rows added to `A` for each point come from the formula of $x$: both sides are multiplied by the denominator, and what is left is linear in the 8 numbers of $H$. `lstsq` solves the system, and with more than four points it finds the solution that is least wrong.

```python
def homography(src, dst):
    """The 3 x 3 matrix that takes src to dst, from at least four pairs of points"""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.append(np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0], 1).reshape(3, 3)

def move(H, points):
    p = np.c_[points, np.ones(len(points))] @ H.T
    return p[:, :2] / p[:, 2:]

marks = np.array([[-1.75, 12], [1.75, 12], [-1.75, 30], [1.75, 30.0]])      # measured with a tape
seen = project(on_road(marks[:, 0], marks[:, 1]))
H = homography(seen, marks)
print("pixels of the four marks:\n", seen.round())
print("pixel (640, 375) is on the road at", move(H, [[640, 375]]).round(1)[0], "metres")
```
```text
pixels of the four marks:
 [[509. 475.]
 [771. 475.]
 [582. 207.]
 [698. 207.]]
pixel (640, 375) is on the road at [ 0.  15.7] metres
```

From the pixel to the road, without knowing where the camera is mounted.

### Step 4: how fast was it going?

The two pixels from the beginning, turned into metres. Divide by the time and multiply by 3.6 to get kilometres per hour.

```python
before, after = project(on_road(np.array([1.0, 1.0]), np.array([40.0, 30.0])))
metres = np.linalg.norm(np.subtract(*move(H, [before, after])))
print(f"the car moved {np.linalg.norm(after - before):.0f} pixels, that is {metres:.1f} metres")
print(f"in 0.5 seconds: {metres / 0.5 * 3.6:.0f} km/h")

print("one pixel lower is worth, on the road:")
for z in (10, 20, 40, 80):
    p = project(on_road(np.array([0.0]), np.array([z])))
    print(f"  at {z} m: {np.linalg.norm(move(H, p + [0, 1]) - move(H, p)):.2f} m")
```
```text
the car moved 51 pixels, that is 10.0 metres
in 0.5 seconds: 72 km/h
one pixel lower is worth, on the road:
  at 10 m: 0.02 m
  at 20 m: 0.07 m
  at 40 m: 0.26 m
  at 80 m: 0.98 m
```

72 km/h. But look at the second part: at 40 metres a pixel is worth 26 centimetres. If the box of the car wobbles by two pixels from one frame to the next, the speed over half a second can be off by about 4 km/h. At 80 metres by about 14. That is why you measure close by and over longer stretches.

### Step 5: six wrong points

This time we use 30 points, with half a pixel of uncertainty. The first six are badly matched.

There is an important detail. The error is in the **pixels**, because that is where we clicked. So we estimate the matrix from the road to the pixels, where the error is measured in the same way everywhere, and then invert it.

```python
ground = np.c_[rng.uniform(-6, 6, 30), rng.uniform(12, 45, 30)]
pixels = project(on_road(*ground.T)) + rng.normal(0, 0.5, (30, 2)) # half a pixel off
pixels[:6] += rng.uniform(80, 200, (6, 2))                                  # six wrong pairs

def ransac(src, dst, tolerance, tries=300):
    best = np.zeros(len(src), bool)
    for _ in range(tries):
        four = rng.choice(len(src), 4, replace=False)
        miss = np.linalg.norm(move(homography(src[four], dst[four]), src) - dst, axis=1)
        if (miss < tolerance).sum() > best.sum():
            best = miss < tolerance
    return homography(src[best], dst[best]), best

def speed(H):
    return np.linalg.norm(np.subtract(*move(H, [before, after]))) / 0.5 * 3.6

H_all = homography(ground, pixels)                                       # from the road to pixels
H_ransac, good = ransac(ground, pixels, tolerance=3)                        # 3 pixels of tolerance
print(f"with all 30 points: {speed(np.linalg.inv(H_all)):.0f} km/h")
print(f"with RANSAC: {speed(np.linalg.inv(H_ransac)):.0f} km/h, keeping {good.sum()}",
      f"and dropping {np.flatnonzero(~good)}")
```
```text
with all 30 points: 16 km/h
with RANSAC: 72 km/h, keeping 24 and dropping [0 1 2 3 4 5]
```

With all the points the speed becomes 16 km/h: a missed fine, or an unfair accusation the other way round. RANSAC finds the six culprits by itself, from number 0 to 5, and gets the 72 back.

### Step 6: seeing the road from above

If we know where each pixel ends up, we can redraw the whole image as if we were looking from above. It is what an app that straightens documents does.

The trick is doing it **backwards**. If you moved each old pixel to its new position, there would be holes where nobody arrives. Instead for each new pixel we ask: where do you come from? That is why `warp` uses the inverse matrix.

```python
v, u = np.mgrid[:720, :1280]
road = move(H, np.c_[u.ravel(), v.ravel()]).reshape(720, 1280, 2)           # metres of each pixel
x, z = road[..., 0], road[..., 1]
view = np.full((720, 1280), 95.0)
view[(abs(abs(x) - 1.75) < 0.1) & (z % 6 < 3)] = 235                        # dashed lines
view[(abs(x) < 1.2) & (abs(z - 18) < 0.5)] = 235                            # a stop line
view[(v < 5) | (z < 0) | (z > 60)] = 40

def warp(img, H_back, shape):
    """For each new pixel, ask where it comes from: this way there are no holes"""
    v, u = np.mgrid[:shape[0], :shape[1]]
    p = move(H_back, np.c_[u.ravel(), v.ravel()]).round().astype(int)
    ok = (p >= 0).all(1) & (p[:, 0] < img.shape[1]) & (p[:, 1] < img.shape[0])
    out = np.zeros(len(p))
    out[ok] = img[p[ok, 1], p[ok, 0]]
    return out.reshape(shape)

S = 20                                                                      # pixels per metre
to_road = np.array([[1 / S, 0, -5], [0, -1 / S, 36], [0, 0, 1]])            # top view -> metres
top = warp(view, np.linalg.inv(H) @ to_road, (26 * S, 10 * S))
columns = np.flatnonzero((top > 200).mean(0) > 0.3)
print("lines in the top view at", (columns / S - 5).round(1)[[0, -1]], "metres")
```
```text
lines in the top view at [-1.8  1.8] metres
```

The two lines of the lane, which converge in the image, are parallel from above and 3.5 metres apart. It is the result you saw in the figure of the road.

### Step 7: the lens

A point near the border, seen with a lens that bends.

```python
def distort(pixels, k):
    """What a wide lens does: points far from the centre move inwards"""
    p = (pixels - K[:2, 2]) / f
    return p * (1 + k * (p ** 2).sum(1, keepdims=True)) * f + K[:2, 2]

def undistort(pixels, k, rounds=20):
    p = q = (pixels - K[:2, 2]) / f
    for _ in range(rounds):
        q = p / (1 + k * (q ** 2).sum(1, keepdims=True))
    return q * f + K[:2, 2]

lens = distort(project(on_road(np.array([5.0]), np.array([10.0]))), k=-0.25)
print("true position [5, 10] | ignoring the lens", move(H, lens).round(2)[0],
      "| correcting it", move(H, undistort(lens, -0.25)).round(2)[0])
```
```text
true position [5, 10] | ignoring the lens [ 4.81 10.25] | correcting it [ 5. 10.]
```

Ignoring the lens moves the point by more than 30 centimetres. There is no direct formula for going back: `undistort` starts from a guess and corrects it several times, until it stops moving.

### Step 8: two cameras

Finally stereo vision, with two cameras 12 centimetres apart. What happens if we get the match wrong by a single pixel?

```python
BASE = 0.12                                                        # metres between the two eyes
for z in (1, 2, 5, 10, 20):
    shift = f * BASE / z
    wrong = f * BASE / (shift - 1)                                          # one pixel of mistake
    print(f"at {z:>2} m | shift {shift:5.1f} px | one pixel wrong: {wrong:.2f} m")
```
```text
at  1 m | shift 120.0 px | one pixel wrong: 1.01 m
at  2 m | shift  60.0 px | one pixel wrong: 2.03 m
at  5 m | shift  24.0 px | one pixel wrong: 5.22 m
at 10 m | shift  12.0 px | one pixel wrong: 10.91 m
at 20 m | shift   6.0 px | one pixel wrong: 24.00 m
```

At one metre the error is one centimetre. At 20 metres it is four metres. The error grows with the **square** of the distance: twice as far, four times as wrong. To see far you need cameras further apart or a longer focal length, and indeed $f$ and $B$ are in the numerator.

Run it: `python learn.py run 5`.

## In production

### Calibrating a camera

$K$ and the distortion are measured once for each camera, with **calibration**. You print a chessboard, glue it onto something rigid and photograph it about twenty times from different angles. OpenCV finds the crossings and looks for the parameters that best explain where they ended up:

```python
import cv2, glob

board = np.zeros((9 * 6, 3), np.float32)
board[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 25          # squares of 25 mm
world, image = [], []
for name in glob.glob("board/*.jpg"):
    grey = cv2.imread(name, cv2.IMREAD_GRAYSCALE)
    found, corners = cv2.findChessboardCorners(grey, (9, 6))
    if found:
        corners = cv2.cornerSubPix(grey, corners, (11, 11), (-1, -1), (3, 30, 0.001))
        world.append(board); image.append(corners)
error, K, dist, _, _ = cv2.calibrateCamera(world, image, grey.shape[::-1], None, None)
print("average error in pixels:", round(error, 2))
```

The last number is the **reprojection error**: you put the points of the chessboard back into the image with the parameters found and measure how far off you are. Below half a pixel is fine. Above one, take the photos again: a bent board, blurred photos or all from the same angle.

### From the road to the numbers

Three functions do the rest: `cv2.undistortPoints` removes the distortion, `cv2.findHomography(..., cv2.RANSAC, 3.0)` estimates the matrix, `cv2.warpPerspective` straightens the image.

With a real system, keep these rules in mind:

- **use the point that touches the ground**, that is the middle of the bottom side of the box. It is the only one really on the plane;
- **measure over several frames**, not just two: the errors balance out;
- **put the calibration points where you will measure**, not all close to the camera;
- **check every day** that some fixed point, such as a pole or a stripe, is still in its place. A gust of wind is enough to make every measurement wrong, with no warning;
- **compare with a real measurement**: have a car with GPS drive past and look at the difference.

### How depth is measured, in practice

| Method | How it works | Strengths | Limits |
|---|---|---|---|
| Homography | A known plane and four points | Any camera | Only for what touches the plane |
| Stereo | Two cameras and the disparity | Works outdoors | Struggles on smooth walls and far away |
| Time of flight, LiDAR | Measures how long light takes to come back | Precise even in the dark | Costs more |
| Network on a single image | Learns what is usually near or far | Any photo | Often without a scale in metres |

Networks that estimate depth from a single photo do not break the earlier rule: they guess, and guess well, based on millions of examples. As you do when you look at a photograph.

## Where it breaks

- **Measuring far from the known points.** Towards the horizon a pixel is worth metres. Draw on the road the area where measurements are reliable and ignore the rest.
- **Using the centre of the box.** The centre of a car is half a metre above the ground. The homography believes it is on the tarmac, and puts it further away than it is.
- **Resizing without updating `K`.** If you halve the image, $f$, $c_x$ and $c_y$ are halved too. The homography must be redone or scaled in the same way.
- **Ignoring the lens.** With a wide angle the errors are small in the middle and large at the borders, so tests done in the middle look perfect.
- **Points in a row.** If three of the four points are on the same line the system has no single solution, and the result is absurd.
- **Roads that climb or dip.** They are not a plane. Split them into stretches, each with its own homography.

## Key terms

| Term | What it means |
|---|---|
| Pinhole model | The camera seen as a tiny hole: each point sends a ray |
| Focal length | How much the camera magnifies; here it is in pixels |
| Intrinsic parameters | Focal length and centre: they depend on the camera |
| Extrinsic parameters | Where the camera is and how it is turned |
| Homography | The 3 × 3 matrix that takes one plane to another |
| RANSAC | Tries small random groups and keeps the solution with most support |
| Distortion | The bending of lines due to the lens |
| Calibration | Measuring focal length, centre and distortion, usually with a chessboard |
| Reprojection error | How many pixels you are off when putting the points back into the image |
| Disparity | How much a point moves between two cameras side by side |
| Stereo vision | Working out distance from disparity |

## Exercise: Depth from two views

From a single image you do not know how far away a point is. From two you do: the two rays cross at a single point. Find it, then discover which matches are wrong.

- **`projection_matrix`** joins camera and position into a 3 × 4 matrix. *Hint: `np.c_[R, t]` puts the rotation and the shift side by side.*
- **`project`** takes 3D points to pixels. *Hint: add a column of 1s, multiply, divide by the third number.*
- **`triangulate`** finds the 3D point from two pixels. *Hint: each view gives two rows that make zero when multiplied by the point. The last row of `Vt` in the SVD is the vector that gets closest to that.*
- **`good_matches`** recognises the right matches. *Hint: put the point you found back into the two images. If it falls far from the starting pixel, or behind a camera, the match is wrong.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 5
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** With $f = 800$, a lorry 4 metres tall takes up 160 pixels. How far away is it? And if the image is halved, how many pixels does it take up and what is $f$? *Hint: the distance does not change.*
2. **Higher up.** Move the camera to 12 metres and redo the table of metres per pixel. At 40 metres is the measurement more or less precise? *Hint: change `HEIGHT` and recompute `H`.*
3. **How many errors can it take?** Raise the wrong points from 6 to 10, 15 and 20 out of 30. When does RANSAC stop working? *Hint: raise `tries` too and look at the difference.*
4. **The roof of the car.** Project a point 1.5 metres above the ground, 20 metres away, and pass it to `H`. Where does it believe it is? *Hint: in `project` the $y$ of the point is `HEIGHT - 1.5`.*

**Done when** you photograph a table or a courtyard at an angle, straighten it to scale with four measured points, and three distances read off the result have an error below 3% compared with the tape.

## Check your understanding

**1. A person 10 metres away is 180 pixels tall. How tall will they be at 30 metres?**

- **A.** 60 pixels
- **B.** 90 pixels
- **C.** 120 pixels

<details>
<summary>Answer</summary>

**A.** Height in the image is divided by distance: three times further away, a third of the height.

</details>

**2. From one image, with nothing else, can you know how far away a point is?**

- **A.** Yes, the position of the pixel is enough
- **B.** Yes, if you know the focal length
- **C.** No: all the points on the same ray land on the same pixel

<details>
<summary>Answer</summary>

**C.** A person 10 metres away and a doll 1 metre away can take up the same pixels. You need one more piece of information.

</details>

**3. You have the homography of the road. Which point of a car's box do you use to know where it is?**

- **A.** The centre of the box
- **B.** The middle of the bottom side, where the wheels touch the ground
- **C.** The top left corner

<details>
<summary>Answer</summary>

**B.** The homography holds only for points on the plane of the road. The roof of the car is not on it.

</details>

**4. You have 30 pairs of points and suspect some are wrong. What does RANSAC do?**

- **A.** It averages all the pairs
- **B.** It always throws away the first six
- **C.** It tries many small random groups and keeps the solution most points agree with

<details>
<summary>Answer</summary>

**C.** Sooner or later a group with no errors comes up. The right points agree with each other, the wrong ones each go their own way.

</details>

**5. With two cameras side by side, when is the estimated distance least precise?**

- **A.** When the object is near
- **B.** When the object is far, because the shift between the two views is only a few pixels
- **C.** It is always the same

<details>
<summary>Answer</summary>

**B.** At 20 metres the shift is 6 pixels. Getting one wrong moves the estimate by 4 metres.

</details>

## Go deeper

- [OpenCV: Camera Calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)
- [First Principles of Computer Vision](https://fpcv.cs.columbia.edu/)
- [OpenCV: Basic concepts of the homography explained with code](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html)

---

[← 4. Filters, edges and classical computer vision](../04-image-filtering/README.md) &nbsp;·&nbsp; [6. Functions, exponentials and logarithms →](../../02-neural-networks-from-scratch/06-functions-exp-log/README.md)
