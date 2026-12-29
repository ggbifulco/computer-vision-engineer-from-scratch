[Computer Vision Engineer from scratch](../../../README.md) / [Actions, 3D and robots](../README.md)

# Visual odometry and SLAM: knowing where you are without GPS

Two photos are enough to understand how you moved. You learn to get the movement from images, to reject wrong matches, to build a map and to correct it when you recognise a place already seen.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 200 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-actions-3d-and-robots/34-visual-odometry-slam/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/visual-odometry-slam)

## Why you need it

A robot vacuum cleaner starts from its base, goes all around the house, passes under the bed, avoids the cat, and an hour later returns exactly to its base. Indoors GPS does not work. How does it know where it is?

It does what you would do in an unknown building. You look at a painting on the wall; you take two steps, the painting has moved to the right, so **you** went to the left. This is **visual odometry**: getting your own movement from how what you see changes.

After twenty minutes of corridors, though, you are no longer so sure. Then you turn a corner and see that painting again. *Ah, I am back here.* And in an instant you fix the whole map you had in your head.

This second part has a name: **SLAM**, *Simultaneous Localization And Mapping*, that is understanding where you are and drawing the map at the same time. The beauty, and the difficulty, is that to know where you are you need the map, and to draw the map you need to know where you are.

The same idea is in augmented reality headsets, in drones that fly indoors, in warehouse robots, in your phone when you place a virtual piece of furniture on the floor.

## How it works

### Two photos, one movement

You take a photo, move, take another. In both you recognise the same points: the corner of the window, the handle, the edge of the painting.

![Two views of the same points](figures/twoviews.en.svg)

Each point seen twice puts a constraint on the movement. If $a$ and $b$ are the directions in which you see the same point in the two photos, it always holds that

$$b^{\top} E \, a = 0$$

In words: the line that starts from the first camera, the one that starts from the second and the segment joining the two cameras must lie **on the same plane**, because they meet at the point. $E$ is called the **essential matrix**, it is a 3×3 table, and it contains the rotation and the direction of the shift. Each pair of points gives one equation. With 8 pairs, $E$ can be found.

### A limit you cannot get around

Photograph a room. Then photograph a perfect model of the room, a hundred times smaller, taking steps a hundred times smaller. The photos are **identical**. So from a single camera you will never know whether you moved a metre or a centimetre: you know the direction, not the length.

The scale must come from outside: two cameras at a known distance (*stereo*), a depth camera, an IMU, or the wheels.

### One step after another, and drift

By joining one movement after another you get the path. But each step has a small error, and starts from where the previous one ended. It is like copying the copy of a copy. The error can only pile up: it is **drift**.

### Recognising a place

When the robot sees again a place already seen, it has a piece of information that does not depend on the road taken. It is the **loop closure**. Now the poses (position and direction at every moment) are tied by different constraints.

![A pose graph](figures/springs.en.svg)

Imagine rings joined by springs. Each spring wants a certain length and a certain angle: the measured ones. When you add the green spring, the whole chain settles. As a formula, you look for the poses $x$ that minimise

$$\sum_{(i,j)} \big\| \, (x_i \to x_j) - z_{ij} \, \big\|^2 \, w_{ij}$$

that is the sum, over all the springs, of how far the movement between two poses is from the measured one $z_{ij}$, each with its weight $w_{ij}$. It is called **pose graph optimization**.

## Build it

### Step 1: the movement from two photos

We create 300 points in a room and look at them from two places. The camera turned by 4 degrees and moved by 95 centimetres. The program sees only the directions of the points, with half a pixel of error.

```python
import numpy as np

def about_y(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def view(P, R, t):
    """Points in the world -> directions seen by a camera. R, t: from world to camera"""
    q = P @ R.T + t; return q[:, :2] / q[:, 2:]

def motion(a, b):
    """The essential matrix from at least eight matching points (8-point algorithm)"""
    A = np.stack([np.outer(np.r_[q, 1], np.r_[p, 1]).ravel() for p, q in zip(a, b)])
    U, _, V = np.linalg.svd(np.linalg.svd(A)[2][-1].reshape(3, 3))
    return U @ np.diag([1, 1, 0]) @ V

def off_line(E, a, b):
    """How far each point falls from the line where it should be"""
    A, B = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]; line = A @ E.T
    return abs((B * line).sum(1)) / np.linalg.norm(line[:, :2], axis=1)

def place(a, b, Ra, ta, Rb, tb):
    """Triangulation: the 3D point where two lines of sight meet"""
    Pa, Pb = np.c_[Ra, ta], np.c_[Rb, tb]
    rows = np.stack([a[0] * Pa[2] - Pa[0], a[1] * Pa[2] - Pa[1],
                     b[0] * Pb[2] - Pb[0], b[1] * Pb[2] - Pb[1]])
    X = np.linalg.svd(rows)[2][-1]; return X[:3] / X[3]

def unpack(E, a, b):
    """Four movements explain E: only one puts the points in front of both cameras"""
    U, _, V = np.linalg.svd(E); W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    U, V = U * np.sign(np.linalg.det(U)), V * np.sign(np.linalg.det(V))
    best, win, I, o = -1, None, np.eye(3), np.zeros(3)
    for R, t in ((r, t) for r in (U @ W @ V, U @ W.T @ V) for t in (U[:, 2], -U[:, 2])):
        X = np.array([place(p, q, I, o, R, t) for p, q in zip(a[:20], b[:20])])
        front = ((X[:, 2] > 0) & ((X @ R.T + t)[:, 2] > 0)).sum()
        if front > best: best, win = front, (R, t)
    return win

def degrees(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))

rng = np.random.default_rng(0); P = rng.uniform((-6, -5, 3), (6, 5, 15), (300, 3))
R, t = about_y(np.radians(-4)), np.array([-0.9, 0.1, -0.3])     # the camera turned and moved 95 cm
a = view(P, np.eye(3), np.zeros(3)) + rng.normal(0, 0.0005, (300, 2))      # half a pixel of noise
b = view(P, R, t) + rng.normal(0, 0.0005, (300, 2))
r, d = unpack(motion(a, b), a, b)
turned = np.degrees(np.arccos((np.trace(r) - 1) / 2))
print(f"rotation {turned:.2f} degrees (true 4.00), direction wrong by {degrees(d, t):.1f} degrees")
print(f"length of the step: found {np.linalg.norm(d):.2f}, true {np.linalg.norm(t):.2f}")
```
```text
rotation 4.01 degrees (true 4.00), direction wrong by 0.1 degrees
length of the step: found 1.00, true 0.95
```

The rotation is right to a hundredth of a degree, the direction to a tenth. And the length of the step? The program says 1.00. It **always** says 1.00: it is a number put there by convention, not a measure.

`unpack` deserves a line. From $E$ come four possible movements, all correct for the algebra. But in three of them the points end up **behind** a camera. Only one is possible in reality.

### Step 2: wrong pairs

In reality the pairs are found by an algorithm that compares the details of the two photos, and sometimes it is wrong: two identical windows, two identical tiles. We make 90 out of 300 false.

```python
def ransac(a, b, tries=300, limit=0.002, seed=0):
    """Many attempts with 8 random pairs: the movement most of the others agree with wins"""
    r = np.random.default_rng(seed); best = np.zeros(len(a), bool)
    for _ in range(tries):
        i = r.choice(len(a), 8, replace=False); ok = off_line(motion(a[i], b[i]), a, b) < limit
        if ok.sum() > best.sum(): best = ok
    for _ in range(5): best = off_line(motion(a[best], b[best]), a, b) < limit         # refine
    return motion(a[best], b[best]), best

wrong = b.copy(); bad = rng.permutation(300)[:90]                # 30% of the matches are wrong
wrong[bad] = rng.uniform(-0.6, 0.6, (90, 2))
_, d1 = unpack(motion(a, wrong), a, wrong)
E, ok = ransac(a, wrong); _, d2 = unpack(E, a[ok], wrong[ok])
print(f"direction wrong by {degrees(d1, t):.0f} degrees, {degrees(d2, t):.1f} with RANSAC")
print(f"kept {ok.sum()} pairs out of 300, wrong ones among them: {ok[bad].sum()}")
```
```text
direction wrong by 73 degrees, 0.2 with RANSAC
kept 209 pairs out of 300, wrong ones among them: 0
```

![The pairs before and after RANSAC](figures/flow.en.svg)

Using everything, the direction is wrong by 73 degrees: useless. With **RANSAC** the error is 0.2 degrees, and among the 209 pairs kept there is not a false one. The idea is simple: 8 random pairs, one movement, *how many of the others agree?* Repeat 300 times. The right pairs all vote for the same thing, the wrong ones scatter.

Why 300 tries? The probability that 8 random pairs are all right is $0.7^8 \approx 0.06$. In 300 tries there are about 17 lucky ones, and one is enough.

### Step 3: two laps of corridors

Now a proper robot, seen from above. It goes twice around a rectangle of corridors, 256 metres, and takes a photo every half metre. It has a depth camera, so it knows the scale. The "photos" here are simplified: a list of recognisable marks, each with its position as seen by the robot, less precise if it is far away.

```python
def along(d, w=40, h=24):
    """The robot's true path: a rectangle of corridors, walked in circles. d = metres walked"""
    d = d % (2 * (w + h)); q = np.pi / 2
    for length, x, y, a in ((w, 0, 0, 0), (h, w, 0, q), (w, w, h, 2 * q), (h, 0, h, 3 * q)):
        if d < length: return np.array([x + d * np.cos(a), y + d * np.sin(a), a])
        d -= length

def join(p, m):
    """Pose p (x, y, angle), then a movement m seen from p"""
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([p[0] + c * m[0] - s * m[1], p[1] + s * m[0] + c * m[1], p[2] + m[2]])

def between(p, q):
    """The movement that leads from p to q, seen from p"""
    c, s = np.cos(p[2]), np.sin(p[2]); d = q[:2] - p[:2]
    a = (q[2] - p[2] + np.pi) % (2 * np.pi) - np.pi
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], a])

rng = np.random.default_rng(1); steps = np.arange(0, 256, 0.5)   # two laps, 2 photos a metre
truth = np.array([along(d) for d in steps])
spot = rng.uniform(0, 128, 900); side = rng.choice([-1.5, 1.5], 900) + rng.normal(0, 0.1, 900)
word = rng.integers(0, 5000, 900)                                # what each mark looks like
twin = np.flatnonzero((spot > 10) & (spot < 22))                 # a hotel: two identical corridors
spot[(spot > 74) & (spot < 86)] = 200
spot = np.r_[spot, spot[twin] + 64]; side = np.r_[side, side[twin]]; word = np.r_[word, word[twin]]
keep = spot < 150; spot, side, word = spot[keep], side[keep], word[keep]
near = np.array([along(d) for d in spot])                        # posters, doors, corners
marks = near[:, :2] + side[:, None] * np.c_[-np.sin(near[:, 2]), np.cos(near[:, 2])]

def look(p):
    """Which marks the robot sees, and where, from itself. The farther, the less precise"""
    d = marks - p[:2]; c, s = np.cos(p[2]), np.sin(p[2])
    q = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]
    seen = (q[:, 0] > 0.5) & (q[:, 0] < 8) & (abs(q[:, 1]) < q[:, 0] + 1) & (abs(q[:, 1]) < 3)
    w, first = np.unique(word[seen], return_index=True); z = q[seen][first]
    return w, z + rng.normal(0, 0.015, z.shape) * np.linalg.norm(z, axis=1, keepdims=True)

def moved(A, B):
    """The movement between two photos, from the marks visible in both"""
    _, i, j = np.intersect1d(A[0], B[0], return_indices=True); a, b = B[1][j], A[1][i]
    ca, cb = a.mean(0), b.mean(0); u, v = a - ca, b - cb
    th = np.arctan2((u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum(), (u * v).sum())
    c, s = np.cos(th), np.sin(th)
    return np.array([*(cb - np.array([[c, -s], [s, c]]) @ ca), th])

photos = [look(p) for p in truth]; path = [truth[0]]
for A, B in zip(photos, photos[1:]): path.append(join(path[-1], moved(A, B)))
path = np.array(path); error = np.linalg.norm(path[:, :2] - truth[:, :2], axis=1)
for m in (10, 40, 128): print(f"after {m:3} metres: {error[steps == m][0]:.2f} m of error")
print(f"over the two laps: {error.mean():.2f} m on average, at worst {error.max():.2f} m")
```
```text
after  10 metres: 0.06 m of error
after  40 metres: 0.66 m of error
after 128 metres: 1.34 m of error
over the two laps: 1.40 m on average, at worst 3.65 m
```

![The estimated path and the true one](figures/drift.en.svg)

After 10 metres the error is 6 centimetres, after 40 it is 66, and at the worst point it exceeds three and a half metres. Each movement, taken alone, is almost perfect. There are 511 of them, one after the other.

Look at what does the most damage: the **angles**. One degree wrong at a bend, after 40 metres of corridor, is worth 70 centimetres.

### Step 4: have I been here before?

For each photo we look among the old ones for the most similar, counting how many marks they share. Above a half, we say "same place". But we set a trap: it is a hotel, and two stretches of corridor are **identical**, same paintings, same doors.

```python
def alike(A, B): return len(np.intersect1d(A[0], B[0])) / len(np.union1d(A[0], B[0]))

loops = []
for j in range(60, len(photos), 4):                              # one in four, against the old ones
    score = [alike(photos[i], photos[j]) for i in range(j - 50)]; i = int(np.argmax(score))
    if score[i] > 0.5: loops.append((i, j))
real = [np.linalg.norm(truth[i][:2] - truth[j][:2]) < 3 for i, j in loops]
print(f"places recognised: {len(loops)}, true {sum(real)}, false {len(real) - sum(real)}")
i, j = loops[real.index(False)]
print(f"photo {j} looks like photo {i} ({alike(photos[i], photos[j]):.0%}), "
      f"but they are {np.linalg.norm(truth[i][:2] - truth[j][:2]):.0f} m apart")
```
```text
places recognised: 69, true 61, false 8
photo 144 looks like photo 16 (67%), but they are 34 m apart
```

It recognises 69 places: 61 true and 8 false. Photo 144 looks two thirds like photo 16, but the two places are 34 metres apart. Looking at the images alone, nobody could tell.

### Step 5: settling the chain

For now we keep only the 61 true loops, and build the graph: 512 poses, 511 springs for the steps, 61 for the returns. The program moves all the poses together, until the springs are at peace.

```python
def tidy(path, edges, robust=False, turns=15):
    """Moves all the poses together until the movements between them agree as much as possible"""
    x = path.copy(); n = len(x)
    for _ in range(turns):
        H = np.zeros((3 * n, 3 * n)); g = np.zeros(3 * n); H[:3, :3] = np.eye(3) * 1e9    # anchor
        for i, j, m, w in edges:
            c, s = np.cos(x[i, 2]), np.sin(x[i, 2]); d = x[j, :2] - x[i, :2]
            e = between(x[i], x[j]) - m; e[2] = (e[2] + np.pi) % (2 * np.pi) - np.pi
            A = np.array([[-c, -s, c * d[1] - s * d[0]], [s, -c, -c * d[0] - s * d[1]], [0, 0, -1]])
            B = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]); W = np.diag(w)
            if robust: W = W / (1 + e @ W @ e / 10) ** 2         # who disagrees a lot counts little
            I, J = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
            H[I, I] += A.T @ W @ A; H[I, J] += A.T @ W @ B; g[I] += A.T @ W @ e
            H[J, I] += B.T @ W @ A; H[J, J] += B.T @ W @ B; g[J] += B.T @ W @ e
        x -= np.linalg.solve(H, g).reshape(n, 3)
    return x

def mistake(x): return np.linalg.norm(x[:, :2] - truth[:, :2], axis=1)

walk = [(k, k + 1, moved(photos[k], photos[k + 1]), (1e4, 1e4, 1e5))
        for k in range(len(photos) - 1)]
close = [(i, j, moved(photos[i], photos[j]), (1e3, 1e3, 1e4)) for i, j in loops]
good = [e for e, ok in zip(close, real) if ok]
fixed = tidy(path, walk + good); print(f"odometry only: {mistake(path).mean():.2f} m on average")
print(f"with {len(good)} true loops: {mistake(fixed).mean():.2f} m")
```
```text
odometry only: 1.40 m on average
with 61 true loops: 0.57 m
```

![Before and after loop closure](figures/closed.en.svg)

The average error drops from 1.40 to 0.57 metres. Not to zero, and rightly so: the loops say that the second lap passes where the first one passed, not where the first one is in the world. The rectangle stays slightly crooked.

### Step 6: the eight false ones

And if we had believed all 69?

```python
broken = tidy(path, walk + close); saved = tidy(path, walk + close, robust=True)
print(f"with the false ones too: {mistake(broken).mean():.2f} m")
print(f"false ones included, but with a robust weight: {mistake(saved).mean():.2f} m")
```
```text
with the false ones too: 16.67 m
false ones included, but with a robust weight: 0.57 m
```

![The map folded by the false loops](figures/broken.en.svg)

16.67 metres. Eight false springs pulled together two opposite sides of the building, and the map folded in on itself. It is **twelve times worse than not correcting anything**.

The remedy is one line: a **robust** weight. If after settling a spring is still very tight, it is probably lying, and you listen to it less. With the same 69 springs you are back to 0.57. It works because the majority is true and the starting odometry is good. If the false ones were many, or all agreed with each other, it would not be enough.

### Step 7: looking at the map

We know the error with respect to the true path only because the world is made up. In the field you look at the map: the same wall, seen on the first and on the second lap, is it drawn once or twice?

```python
def doubled(x):
    """The same mark drawn on lap one and on lap two: how far apart are the two copies?"""
    spots = [{}, {}]
    for k, (w, z) in enumerate(photos):
        c, s = np.cos(x[k, 2]), np.sin(x[k, 2]); here = z @ np.array([[c, s], [-s, c]]) + x[k, :2]
        for name, q in zip(w, here):
            spots[k >= 256].setdefault(name, []).append(q)
    gap = [np.linalg.norm(np.median(spots[0][w], 0) - np.median(spots[1][w], 0))
           for w in spots[0] if w in spots[1] and w not in set(word[twin])]
    return np.median(gap)

for name, x in (("odometry only", path), ("after closing the loops", fixed)):
    print(f"{name}: each wall is drawn twice, {100 * doubled(x):.0f} cm apart")
```
```text
odometry only: each wall is drawn twice, 131 cm apart
after closing the loops: each wall is drawn twice, 3 cm apart
```

From 131 centimetres to 3. For a robot that must pass through a door 80 wide, it is the difference between working and standing still.

Run it: `python learn.py run 34`.

## In production

### The three parts of a real system

| Part | What it does | How often |
|---|---|---|
| Tracking | The movement since the last photo | Every photo, 30 times a second |
| Local map | Settles together the last poses and the 3D points (*bundle adjustment*) | Every *keyframe*, a photo that adds something new |
| Loop closure | Looks for places already seen and corrects everything | Rarely, in a separate process |

They go in different threads, because tracking can never wait for the other two.

### Which sensors

| Sensors | Scale | Weak point |
|---|---|---|
| One camera | No | Rotations on the spot; white walls |
| One camera plus IMU | Yes, after some movement | It must be calibrated and synchronised well |
| Stereo or depth | Yes, at once | Range limited to a few metres |
| LiDAR | Yes | Long smooth corridors, all the same |

The most common choice for drones, headsets and phones is **one camera plus an IMU**. They complete each other: when the photo is blurred, the IMU keeps the thread.

### Starting from something that exists

Do not write a SLAM for a product. **RTAB-Map** integrates well with ROS 2 and depth cameras; **ORB-SLAM3** is a reference in research, but it has a GPLv3 licence, to be read before putting it in a closed product. **COLMAP** reconstructs a scene without hurry, starting from photos, and is useful for creating reference maps.

The movement between two photos, with OpenCV, is a few lines:

```python
import cv2

def step(gray1, gray2, K):
    """K: the camera matrix from the calibration"""
    orb = cv2.ORB_create(2000)                                  # recognisable details
    k1, d1 = orb.detectAndCompute(gray1, None)
    k2, d2 = orb.detectAndCompute(gray2, None)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    a = cv2.KeyPoint_convert(k1, [m.queryIdx for m in good])
    b = cv2.KeyPoint_convert(k2, [m.trainIdx for m in good])
    E, mask = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
    inliers, R, t, mask = cv2.recoverPose(E, a, b, K, mask=mask)
    return R, t, inliers                                        # few inliers: do not trust it
```

The line with `0.75` keeps a pair only if the best is *clearly* better than the second: two identical windows are rejected at once.

### Measuring

- **ATE** (*absolute trajectory error*): the average distance from the true path, after overlaying the two paths. It says whether the map is right.
- **RPE** (*relative pose error*): the error over short stretches, for example every 10 metres. It says how good the odometry is.
- **How often it gets lost**, and how long it takes to find itself again. For a product it is often the number that matters most.

The tool `evo` computes them. The truth comes from public datasets, such as TUM RGB-D and KITTI, and then from a path of **yours**: marks on the floor, measured with a tape.

### When it gets lost

It will happen: lights off, someone in front of the lens, the robot picked up by hand. You need a behaviour decided beforehand.

1. Notice it: few inliers, or the IMU disagreeing.
2. Stop, or go on slowly with wheels and IMU.
3. Look for a known place (*relocalization*).
4. If it does not find one, ask for help. Never make up a position.

### Today's map and tomorrow's

Furniture moves, shops change their windows. A map must be updated, with rules: what gets added, what gets forgotten, who approves. And a map of the inside of a home is personal data: decide where it lives, and whether it really has to leave the robot.

## Where it breaks

- **Turning on the spot.** With a single camera and no shift, 3D points cannot be computed. Move a little sideways too.
- **White walls and darkness.** No details, no pairs. Count the inliers and warn below a threshold.
- **People and cars.** If half of the image is a bus setting off, RANSAC may believe that it is you who is moving. Exclude moving objects with a detector.
- **A loop accepted only because the photos look alike.** Check the geometry too, and ask for three confirmations in a row.
- **The position that jumps.** After a loop closure the map corrects itself all at once. Whoever drives the robot must use the continuous position from the odometry, not the corrected one.
- **An old calibration.** A changed lens or a refocused one and everything drifts more, with no errors in the logs.
- **Always testing the same corridor.** Test with different light, in the opposite direction, after a week.

## Key terms

| Term | What it means |
|---|---|
| Visual odometry | Getting your own movement from images |
| SLAM | Understanding where you are and drawing the map together |
| Pose | Position and direction at a given moment |
| Essential matrix | The table that links the two views of a scene |
| RANSAC | Many tries with a little random data; the one with most agreement wins |
| Inlier | A pair that agrees with the movement found |
| Triangulation | Finding a 3D point from two directions |
| Drift | The error that piles up step after step |
| Loop closure | Recognising a place and correcting the path |
| Pose graph | Poses tied by measured movements |
| Bundle adjustment | Settling poses and 3D points together |
| Keyframe | A photo kept because it adds information |

## Exercise: From two photos to a map

Write the pieces that lead from recognised points to a corrected path.

- **`essential`** finds the matrix `E` from at least 8 pairs. *Hint: each pair gives the row `outer([b, 1], [a, 1])`; take the last row of `Vt` from the SVD, then make `E` valid with singular values 1, 1, 0.*
- **`triangulate`** finds the 3D point seen by two cameras.
- **`ransac`** resists wrong pairs. *Hint: use `distance`, already written, to count who agrees.*
- **`compose`** and **`relative`** join and compare poses in two dimensions. *Hint: one is the inverse of the other, and the angle must be brought back between −π and π.*
- **`close_loop`** spreads the closing error along the path. *Hint: pose `i` out of `n` gets the share `i / (n - 1)`.*
- **`ate`** measures the error after overlaying the two paths.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 34
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **How much can RANSAC take?** Bring the false pairs from 30% to 50% and to 70%. *Hint: first compute how many tries you need, with $0.5^8$ and $0.3^8$.*
2. **Fewer loops.** Keep only one loop, the last. How much does the map improve? *Hint: often the first loop does most of the work.*
3. **A compass.** Add to the poses a measure of the absolute direction, with 2 degrees of error. *Hint: it is a spring that touches a single pose. Look at how much the drift drops, even without loops.*
4. **Real data.** Download a sequence from TUM RGB-D, use `step` on nearby photos, join the movements and compare with the truth using `evo`. *Hint: with a single camera, make it align the scale too with `evo_ape tum --align --correct_scale`.*

**Done when** you can explain why the scale cannot be seen, false pairs do not ruin the movement, drift is measured as a percentage of the metres covered, a false loop does not fold the map, and the robot knows what to do when it gets lost.

## Check your understanding

**1. With a single camera, what can you not know about the movement between two photos?**

- **A.** How much it rotated
- **B.** In which direction it moved
- **C.** How many metres it covered

<details>
<summary>Answer</summary>

**C.** A real room and its scale model, with steps in proportion, give identical photos. The scale must come from another sensor.

</details>

**2. 30% of the point pairs are wrong. What does RANSAC do?**

- **A.** Averages them all
- **B.** Tries with a few random pairs, many times, and keeps the movement most pairs agree with
- **C.** Asks a person

<details>
<summary>Answer</summary>

**B.** The right pairs agree with each other. The wrong ones each go their own way.

</details>

**3. Why does visual odometry, alone, get more and more wrong?**

- **A.** Each step starts from the end of the previous one, and small errors pile up
- **B.** The camera gets dirty
- **C.** There are too many photos

<details>
<summary>Answer</summary>

**A.** An error of half a degree at a bend shifts everything that comes after.

</details>

**4. What is a loop closure?**

- **A.** The end of the program
- **B.** Recognising a place already seen and using it to correct the whole path
- **C.** A test lap

<details>
<summary>Answer</summary>

**B.** In our example, the walls drawn twice go from 131 to 3 centimetres apart.

</details>

**5. Two corridors of a hotel are identical. What happens if the robot mixes them up?**

- **A.** Nothing, it corrects itself
- **B.** It loses a little time
- **C.** A few false loops are enough to fold the whole map

<details>
<summary>Answer</summary>

**C.** With 8 false ones out of 69 the error rises from 1.40 to 16.67 metres: much worse than not correcting anything.

</details>

## Go deeper

- [Introduction to Visual SLAM (free book)](https://github.com/gaoxiang12/slambook-en)
- [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3)
- [evo: measuring a trajectory](https://github.com/MichaelGrupp/evo)

---

[← 33. Sensor fusion: camera, LiDAR, radar and IMU together](../33-sensor-fusion/README.md) &nbsp;·&nbsp; [35. Attention: how words influence each other →](../../06-transformers-and-multimodal-models/35-attention/README.md)
