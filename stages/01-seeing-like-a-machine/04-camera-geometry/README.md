[Computer Vision Engineer from scratch](../../../README.md) / [Seeing like a machine](../README.md)

# Camera geometry

From world to pixel and back: projection, calibration, homographies.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/04-camera-geometry/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/camera-geometry)

## Why you need it

A detector says "car at pixel 812, 430". The business wants to know how many metres away it is and how fast it moves. The bridge between pixels and metres is geometry, which no amount of data replaces and which is often solved with four points and a linear system.

## How it works

The basic model is the **pinhole**: a point `(X, Y, Z)` lands on pixel `u = f·X/Z + cx`, `v = f·Y/Z + cy`. Dividing by `Z` is perspective: far things look small.

- **Intrinsics**: focal length `f` and centre `(cx, cy)`, belonging to the camera.
- **Extrinsics**: rotation and translation, that is, where it stands.
- **Distortion**: lenses bend lines, fix it before measuring.

If the points of interest lie on a **plane**, such as a road or a pitch, pixel → metres is a 3×3 matrix called a **homography**. Four correspondences are enough to compute it. With imperfect matches you use **RANSAC**: try many groups of four and keep the one most points agree with.

## Build it

A virtual camera looks at a road. We estimate the homography from known points, some of them wrong, and measure a car's speed.

```python
import numpy as np
rng = np.random.default_rng(0)

# Camera 6 m above the road, tilted down by 20 degrees
f, cx, cy = 1000, 640, 360
K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
a = np.deg2rad(20)
R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])

def project(ground):                                   # ground = (x right, z forward) in metres
    P = np.c_[ground[:, 0], np.full(len(ground), 6.0), ground[:, 1]]   # y points down, road at +6
    q = P @ R.T @ K.T
    return q[:, :2] / q[:, 2:]                         # perspective division

def homography(src, dst):                              # direct linear transform with normalisation
    def norm(p):
        m, s = p.mean(0), np.sqrt(2) / np.linalg.norm(p - p.mean(0), axis=1).mean()
        T = np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
        return np.c_[p, np.ones(len(p))] @ T.T, T
    (s, Ts), (d, Td) = norm(src), norm(dst)
    A = []
    for (x, y, _), (u, v, _) in zip(s, d):
        A += [[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]]
    H = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)     # the null direction
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]

def apply(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:]

def ransac(src, dst, tol, tries=500):
    best = np.zeros(len(src), bool)
    for _ in range(tries):
        i = rng.choice(len(src), 4, replace=False)
        ok = np.linalg.norm(apply(homography(src[i], dst[i]), src) - dst, axis=1) < tol
        if ok.sum() > best.sum(): best = ok
    return homography(src[best], dst[best]), best

ground = np.c_[rng.uniform(-6, 6, 30), rng.uniform(12, 45, 30)]
pixels = project(ground) + rng.normal(0, 0.5, (30, 2))
pixels[:6] += rng.uniform(80, 200, (6, 2))              # six wrong correspondences

car = project(np.array([[1.0, 40.0], [1.0, 30.0]]))     # 10 m in 0.5 s = 72 km/h
def speed(H): p = apply(H, car); return np.linalg.norm(p[1] - p[0]) / 0.5 * 3.6

H_all = homography(pixels, ground)
H, inliers = ransac(pixels, ground, tol=0.5)
print("car moved", np.linalg.norm(car[1] - car[0]).round(), "pixels")
print(f"true 72.0 km/h | all points {speed(H_all):.1f} | RANSAC {speed(H):.1f} using {inliers.sum()} of 30 points")
```

Run it: `python learn.py run 4`. On a laptop CPU it prints (times will differ):

```text
car moved 51.0 pixels
true 72.0 km/h | all points 62.7 | RANSAC 71.7 using 24 of 30 points
```

## In production

Calibrate each camera with a chessboard and about twenty views (`cv2.calibrateCamera`), then store the parameters with the video stream. For an object use the point where it **touches the ground**, the middle of the box's bottom edge: only that lies on the plane. Check a few fixed points periodically: one knock and every measurement slides.

## Where it breaks

- **Measuring far from the calibration points.** Near the horizon one pixel is worth metres: error explodes.
- **Resizing without updating `K`.** Halve the image and focal length and centre halve too.
- **Ignoring wide-angle distortion.** Roads at the edges come out curved.

## Exercise: Depth from two views

One image cannot give you distance; two can. Triangulate a point from its position in two calibrated cameras, then use the reprojection error to spot matches that are wrong.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 4
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Film a table or courtyard from any angle and produce a top-down view to scale. **Done when** you measure three distances on the rectified image within 3% of the tape measure.

## Check your understanding

**1. From one image and nothing else, can you know a point's distance?**

- **A.** Yes, from the pixel
- **B.** Yes, from the focal length
- **C.** No: all points on the same ray land on the same pixel

<details>
<summary>Answer</summary>

**C.** You need a constraint: a known plane, a known size, a second view.

</details>

**2. When is a homography exact?**

- **A.** When the points lie on a plane, or the camera only rotates
- **B.** Always
- **C.** Only on black and white images

<details>
<summary>Answer</summary>

**A.** Objects off the plane suffer parallax and come out distorted.

</details>

## Go deeper

- [OpenCV: Camera Calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)
- [First Principles of Computer Vision](https://fpcv.cs.columbia.edu/)

---

[← 3. Filters, edges and classical vision](../03-image-filtering/README.md) &nbsp;·&nbsp; [5. Gradients and autodiff from scratch →](../../02-neural-networks-from-scratch/05-gradients-autodiff/README.md)
