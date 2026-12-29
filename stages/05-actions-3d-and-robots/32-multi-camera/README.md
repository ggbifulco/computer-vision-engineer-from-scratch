[Computer Vision Engineer from scratch](../../../README.md) / [Actions, 3D and robots](../README.md)

# Many cameras, a single scene

Four cameras watch the same hall and count 29 people. There are 8. You learn to batch the streams, to align the clocks, to bring everything onto a single map and to recognise who goes from one hall to another.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 180 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-actions-3d-and-robots/32-multi-camera/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/multi-camera)

## Why you need it

A museum wants to know how many people there are in each hall, and how they move from one to another. It already has the cameras: four in the large hall, one per corner, so that nobody stays hidden behind a column.

Your detector works beautifully on each video. You connect the four cameras, add up, and the panel says **29 people**. There are 8 in the hall.

No model made a mistake. Each camera counted correctly what it saw. The problem is that a system with many cameras is not *a system with one camera, repeated*. New questions appear:

- how do 16 videos fit on a single GPU?
- are the four images from the **same instant**?
- is the person in image A the same as in image B?
- whoever leaves one hall and enters another, with nobody seeing them in between, is it still the same person?

They are the questions of warehouses, stadiums, crossroads, supermarkets without checkouts. And they are the ones that separate a demo from an installation.

## How it works

### Filling the GPU, not stressing it

Every time you call the GPU you pay a fixed cost: preparing, copying, starting. Then a cost for each image. If the fixed one is $a$ and the one per image is $b$, a batch of $n$ images costs

$$t(n) = a + b \cdot n$$

and each image costs $a/n + b$. With large batches the fixed cost almost disappears. But to fill a batch you must **wait** for the frames to arrive, so you set a limit: *leave when you are full, or after 30 milliseconds*. With many cameras the wait is short, because frames arrive all the time.

### A single map

A pixel of camera A cannot be compared with a pixel of B. **Metres on the floor** can. For each camera you compute a homography: the 3×3 table that leads from the pixels of the image to the metres of the floor, which you met in the lesson on camera geometry. Four marks on the ground whose position you know are enough, eight are better.

From each box you take the bottom centre point, where the feet touch the ground. The head is not on the floor, and on the map it would end up metres further on.

### The same instant

Each camera has its own clock, and clocks drift. A person walks at about 1.3 metres a second. If two clocks differ by $\Delta t$, the two positions differ by

$$\text{error} = v \cdot \Delta t$$

With 0.7 seconds it makes 90 centimetres: enough for one person to become two.

![With the clocks wrong and right](figures/hall.en.svg)

*Four cameras in the corners, eight people. On the left the green dots come from the future.*

### Two very different cases

If the cameras **overlap**, position solves almost everything: two detections in the same spot, at the same instant, are the same person.

If they do **not** overlap, position does not help. Two clues are left:

- **appearance**, summed up in a vector by a *re-identification* (Re-ID) network: clothes, backpack, build;
- **the travel time**: 40 metres take half a minute, not five seconds.

Neither is enough alone. Together they are, as you will see.

## Build it

### Step 1: sixteen cameras, one GPU

We simulate 16 cameras at 15 frames per second. Let us suppose that each call to the GPU costs a fixed 4 ms plus 1.1 ms per image: measure your values and replace them.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

def serve(cameras, size, wait, fps=15, seconds=20, seed=0):
    """A batch leaves when it has `size` frames or when the oldest one waited `wait` ms"""
    rng = np.random.default_rng(seed); gap = 1000 / fps
    arrive = np.sort(np.concatenate([rng.uniform(0, gap) + gap * np.arange(seconds * fps)
                                     for _ in range(cameras)]))
    free = busy = 0.0; delays = []; i = 0
    while i < len(arrive):
        start = max(free, min(arrive[min(i + size, len(arrive)) - 1], arrive[i] + wait))
        n = min(size, np.searchsorted(arrive, start, "right") - i); cost = 4 + 1.1 * n    # ms
        free = start + cost; busy += cost; delays += list(free - arrive[i:i + n]); i += n
    return busy / arrive[-1], np.percentile(delays, 95)

for size in (1, 4, 8, 16):
    load, slow = serve(16, size, 30)
    print(f"batch up to {size:2}: GPU busy {load:4.0%}, 95% ready within {slow:,.0f} ms")
```
```text
batch up to  1: GPU busy 122%, 95% ready within 4,262 ms
batch up to  4: GPU busy  50%, 95% ready within 37 ms
batch up to  8: GPU busy  38%, 95% ready within 37 ms
batch up to 16: GPU busy  38%, 95% ready within 45 ms
```

![How busy the GPU is](figures/batches.en.svg)

One frame at a time the work **does not fit**: it needs 122% of the GPU, and the queue grows without end. Already in groups of 4 it drops to 50%. Beyond 8 nothing changes any more, because the 30 ms limit makes the batch leave before it is full. Same model, same card.

### Step 2: from pixels to metres

We create a hall of 20 × 14 metres with four simulated cameras in the corners. For each one we use eight marks on the floor to compute the homography, and then measure the error.

```python
class Camera:
    """A pinhole camera on a wall, looking down at the floor"""
    def __init__(self, x, y, turn, tilt=35, height=4, f=1100):
        a, b = np.radians(turn), np.radians(tilt)
        ahead = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), -np.sin(b)])
        right = np.array([np.sin(a), -np.cos(a), 0]); down = np.cross(ahead, right)
        self.R = np.stack([right, down, ahead]); self.at = np.array([x, y, height]); self.f = f
        self.clock = 0.0                                         # seconds of error
    def shoot(self, floor):
        """Points on the floor, in metres -> pixels, and whether they fall in the picture"""
        q = (np.c_[floor, np.zeros(len(floor))] - self.at) @ self.R.T
        uv = self.f * q[:, :2] / q[:, 2:] + (960, 540)
        return uv, (q[:, 2] > 1) & (uv > 0).all(1) & (uv < (1920, 1080)).all(1)

def homography(a, b):
    """The 3x3 table that sends points a to points b (at least four pairs)"""
    rows = [r for (x, y), (u, v) in zip(a, b) for r in
            ([x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v])]
    return np.linalg.svd(np.array(rows, float))[2][-1].reshape(3, 3)

def apply(H, pts): q = np.c_[pts, np.ones(len(pts))] @ H.T; return q[:, :2] / q[:, 2:]

rng = np.random.default_rng(0)
cams = {"A": Camera(0, 0, 45), "B": Camera(20, 0, 135),          # a hall of 20 x 14 metres
        "C": Camera(20, 14, 225), "D": Camera(0, 14, -45)}
grid = np.stack(np.meshgrid(np.linspace(1, 19, 10), np.linspace(1, 13, 7)), -1).reshape(-1, 2)
to_floor = {}
for name, c in cams.items():
    uv, seen = c.shoot(grid); marks = rng.permutation(np.flatnonzero(seen))[:8]  # tape marks
    to_floor[name] = homography(uv[marks] + rng.normal(0, 1, (8, 2)), grid[marks])
    back = apply(to_floor[name], uv[seen] + rng.normal(0, 3, uv[seen].shape))
    off = np.linalg.norm(back - grid[seen], axis=1)
    far = np.linalg.norm(grid[seen] - c.at[:2], axis=1) > 10
    print(f"camera {name}: sees {seen.mean():.0%} of the floor, "
          f"error {off[~far].mean():.2f} m near, {off[far].mean():.2f} m far")
```
```text
camera A: sees 96% of the floor, error 0.04 m near, 0.12 m far
camera B: sees 96% of the floor, error 0.05 m near, 0.13 m far
camera C: sees 96% of the floor, error 0.03 m near, 0.14 m far
camera D: sees 96% of the floor, error 0.08 m near, 0.13 m far
```

Far from the camera the error is more than double, because there one pixel covers more floor. Keep it in mind: when two cameras see the same person, the **closer** one is right more often.

### Step 3: finding the wrong clock

Eight people walk around the hall. Camera C's clock is 0.7 seconds ahead, but let us pretend we do not know. To find out we try moving its detections in time, and look at when they land on those of camera A.

```python
class People:
    """People who walk along smooth paths, at about 1.3 metres a second"""
    def __init__(self, n=8, seed=1):
        r = np.random.default_rng(seed); self.c = r.uniform((5, 4), (15, 10), (n, 2))
        self.size = r.uniform(2, 4, (n, 2))
        self.turn = 1.3 / self.size.mean(1) * r.choice([-1, 1], n)
        self.start = r.uniform(0, 7, (n, 2)); self.look = r.normal(size=(n, 16))     # clothes
    def where(self, t):
        a = self.start + (self.turn * t)[:, None]
        return self.c + self.size * np.c_[np.cos(a[:, 0]), np.sin(a[:, 1])]

crowd = People()

def watch(name, t, rng, miss=0.1, blur=0.6):
    """What a camera reports: positions on the floor, looks, and who they are (only to check)"""
    c = cams[name]; uv, seen = c.shoot(crowd.where(t + c.clock)); seen &= rng.random(len(uv)) > miss
    who = np.flatnonzero(seen); uv = uv[who] + rng.normal(0, 3, (len(who), 2))
    return apply(to_floor[name], uv), crowd.look[who] + rng.normal(0, blur, (len(who), 16)), who

def distance(p, q): return np.linalg.norm(p[:, None] - q[None], axis=2)

cams["C"].clock = 0.7                                            # its clock is wrong, nobody knows
times = np.arange(0, 60, 0.2)
log = {c: [watch(c, t, rng) for t in times] for c in cams}

def gap(a, b, shift):
    """Average distance between the people of a and the closest ones of b, moved by some frames"""
    d = [distance(log[a][i][0], log[b][i + shift][0]).min(1).mean()
         for i in range(20, len(times) - 20) if len(log[a][i][0]) and len(log[b][i + shift][0])]
    return np.mean(d)

lag = {}
for name in "BCD":
    score = {k: gap("A", name, k) for k in range(-10, 11)}; k = min(score, key=score.get)
    lag[name] = k * 0.2
    print(f"camera {name}: best shift {lag[name]:+.1f} s, "
          f"distance {score[0]:.2f} m -> {score[k]:.2f} m")
```
```text
camera B: best shift +0.0 s, distance 0.36 m -> 0.36 m
camera C: best shift -0.8 s, distance 1.02 m -> 0.45 m
camera D: best shift +0.0 s, distance 0.39 m -> 0.39 m
```

![The search for the shift](figures/lag.en.svg)

The minimum falls at −0.8 seconds. Frames arrive every 0.2, so you cannot be more precise than that without interpolating. Nobody touched the camera and nobody labelled anything: **the people walking are the measuring instrument**.

### Step 4: counting only once

We join nearby detections, starting from the closest pairs. The rule that avoids disasters: two detections of the **same** camera are always two different people.

```python
def merge(seen, limit=1.0):
    """Joins the closest pairs first. Two detections of the same camera are never the same person"""
    pts = np.concatenate([s[0] for s in seen])
    cam = np.repeat(np.arange(len(seen)), [len(s[0]) for s in seen])
    group = np.arange(len(pts)); d = distance(pts, pts); i, j = np.triu_indices(len(pts), 1)
    for a, b in sorted(zip(i, j), key=lambda ab: d[ab]):
        if d[a, b] > limit: break
        x, y = group == group[a], group == group[b]
        if group[a] != group[b] and not set(cam[x]) & set(cam[y]): group[y] = group[a]
    keep = np.unique(group); look = np.concatenate([s[1] for s in seen])
    return (np.stack([pts[group == g].mean(0) for g in keep]),
            np.stack([look[group == g].mean(0) for g in keep]))

shift = {"A": 0} | {n: round(v / 0.2) for n, v in lag.items()}; steps = range(20, len(times) - 20)
def views(i, fix=True): return [log[c][i + fix * shift[c]] for c in cams]

count = {"adding the cameras up": [sum(len(v[0]) for v in views(i)) for i in steps],
         "one map, clocks wrong": [len(merge(views(i, False))[0]) for i in steps],
         "one map, clocks right": [len(merge(views(i))[0]) for i in steps]}
for name, v in count.items():
    right = np.mean(np.array(v) == 8); print(f"{name}: {np.mean(v):4.1f} people, right {right:.0%}")
```
```text
adding the cameras up: 28.7 people, right 0%
one map, clocks wrong: 10.0 people, right 8%
one map, clocks right:  8.0 people, right 98%
```

![How many people?](figures/counts.en.svg)

From 28.7 to 10 with the map. From 10 to 8 with the clocks right. The count is correct in 98% of moments, against 8%. Whoever skips step 3 spends weeks improving a detector that is not to blame.

### Step 5: following everyone on the map

Now tracking is done **only once**, on the common map, not for each camera. To make it realistic, every 20 seconds the network fails for 3 seconds and nothing arrives.

```python
def follow(use_look, limit=1.0, patience=25):
    """Tracks on one map. Every 20 seconds the network fails for 3. Counts identity changes"""
    tracks, last, swaps, new = [], {}, 0, 0
    for i in steps:
        pos, look = merge(views(i)) if i % 100 >= 15 else (np.empty((0, 2)), np.empty((0, 16)))
        cost = np.full((len(tracks), len(pos)), 99.0)
        for k, t in enumerate(tracks):
            t["age"] += 1; t["speed"] = t["speed"] * 0.95; t["pos"] = t["pos"] + t["speed"]
            near = np.linalg.norm(pos - t["pos"], axis=1); far = near > limit + 0.3 * (t["age"] - 1)
            cost[k] = near + (np.linalg.norm(look - t["look"], axis=1) if use_look else 0)
            cost[k][far] = 99
        used = set()
        for k, j in zip(*linear_sum_assignment(cost)):
            if cost[k, j] < 99:
                t = tracks[k]; used.add(j); miss = pos[j] - t["pos"]
                t["speed"] = t["speed"] + 0.3 * miss / t["age"]; t["pos"] = pos[j]; t["age"] = 0
                t["look"] = 0.9 * t["look"] + 0.1 * look[j]
        for j in set(range(len(pos))) - used:
            tracks.append(dict(pos=pos[j], speed=np.zeros(2), look=look[j], age=0, id=new))
            new += 1
        tracks = [t for t in tracks if t["age"] <= patience]
        if not len(pos): continue
        truth = crowd.where(times[i]); d = distance(truth, np.array([t["pos"] for t in tracks]))
        for person, k in zip(*linear_sum_assignment(d)):
            now = tracks[k]["id"]; swaps += last.get(person, now) != now and d[person, k] < 1
            if d[person, k] < 1: last[person] = now
    return swaps, new

for name, look in (("position only", False), ("position and clothes", True)):
    swaps, new = follow(look)
    print(f"{name:21}{swaps} identity changes, {new} tracks for 8 people")
```
```text
position only        14 identity changes, 8 tracks for 8 people
position and clothes 4 identity changes, 8 tracks for 8 people
```

In three seconds a person covers four metres and may turn. With position alone, when the network returns the identities get swapped 14 times. Appearance reduces them to 4. Not to zero: two people crossing half a metre apart remain a difficult case.

### Step 6: the corridor

Thirty people leave one hall and enter another, 40 metres away. No camera in between. Appearance is much noisier: different light, different angle.

```python
def corridor(n=30, seed=2, blur=1.6):
    """People leave a hall and enter another one 40 metres away, where no camera looks in between"""
    r = np.random.default_rng(seed); out = np.sort(r.uniform(0, 240, n)); walk = r.normal(31, 4, n)
    look = r.normal(size=(n, 16)); mixed = r.permutation(n)      # the order in which they arrive
    see = lambda: look + r.normal(0, blur, look.shape)
    return out, see(), (out + walk)[mixed], see()[mixed], mixed

def match(use_look, use_time, seed):
    out, a, into, b, truth = corridor(seed=seed); cost = np.zeros((len(out), len(into)))
    if use_look: cost += distance(a, b) ** 2 / (4 * 1.6**2)      # how unlikely are these clothes
    if use_time:
        trip = into[None] - out[:, None]; cost += (trip - 31) ** 2 / (2 * 4**2)      # and this walk
        cost[trip <= 0] = 1e4
    i, j = linear_sum_assignment(cost); return (truth[j] == i).mean()

for name, look, clock in (("clothes only", 1, 0), ("walking time only", 0, 1), ("both", 1, 1)):
    print(f"{name:18}{np.mean([match(look, clock, s) for s in range(40)]):.0%} recognised")
```
```text
clothes only      20% recognised
walking time only 57% recognised
both              80% recognised
```

![Who has arrived?](figures/corridor.en.svg)

Clothes alone: 20%. Time alone: 57%. Together: **80%**. In the code the two clues are added up because each is written as "how unlikely it is", so in the same unit. It is the same reasoning as the Kalman filter: weighing each source by how reliable it is.

20% of errors remain. For statistics on flows it is perfectly fine. For charging a credit card it is not.

### Step 7: someone hit camera B

A ladder touches camera B, which is now 40 centimetres lower. The image is perfect. How do you notice?

```python
def health(moved=None):
    """How far the people of each camera are from those the others see. No labels needed"""
    r = np.random.default_rng(5); out = {}
    if moved: cams[moved].at = cams[moved].at + (0, 0, -0.4)     # hit by a ladder: 40 cm lower
    shots = {c: [watch(c, t, r)[0] for t in np.arange(0, 20, 0.5)] for c in ("A", "B", "D")}
    if moved: cams[moved].at = cams[moved].at + (0, 0, 0.4)
    for c in shots:
        rest = [o for o in shots if o != c]
        out[c] = np.median(np.concatenate([distance(shots[c][k], shots[o][k]).min(1)
                                           for o in rest for k in range(40) if len(shots[c][k])]))
    return {c: f"{v:.2f} m" for c, v in out.items()}

print("a normal day:        ", health()); print("someone hit camera B:", health("B"))
```
```text
a normal day:         {'A': '0.14 m', 'B': '0.15 m', 'D': '0.15 m'}
someone hit camera B: {'A': '0.54 m', 'B': '1.38 m', 'D': '0.65 m'}
```

![The check between cameras](figures/health.en.svg)

Each camera checks the others. The one that was hit agrees with nobody, and its distance grows more than all the rest. This number, computed every hour and with a threshold, is worth more than any monthly inspection.

Run it: `python learn.py run 32`.

## In production

### GStreamer and DeepStream

Decoding 16 videos on the CPU fills it before even getting to the model. The solution is to decode **on the GPU** and never bring the pixels back.

**GStreamer** is a library that assembles a chain of pieces: read, decode, resize. **DeepStream**, by NVIDIA, adds pieces that work in the GPU's memory: `nvstreammux` gathers the videos into a batch, `nvinfer` runs the model, `nvtracker` follows the objects.

```bash
gst-launch-1.0 \
  nvstreammux name=mux batch-size=2 width=1280 height=720 \
              live-source=1 batched-push-timeout=33000 ! \
  nvinfer config-file-path=detector.txt batch-size=2 ! \
  nvtracker ll-lib-path=libnvds_nvmultiobjecttracker.so ! \
  fakesink \
  uridecodebin uri=rtsp://10.0.0.11/stream ! nvvideoconvert ! mux.sink_0 \
  uridecodebin uri=rtsp://10.0.0.12/stream ! nvvideoconvert ! mux.sink_1
```

`batched-push-timeout` is the waiting limit of step 1, in microseconds. With `batch-size` equal to the number of cameras, each round takes one frame from each.

The rest of the system, that is map, clocks and identities, is **your code**, and it can run on a CPU: it receives only positions and vectors, not images.

### Clocks, for real

| Method | Precision | When |
|---|---|---|
| Time of arrival at the server | hundreds of ms, variable | Never, if you can avoid it |
| NTP on the cameras and time inside the stream | 10-50 ms | The minimum for an installation |
| PTP on a dedicated network | less than 1 ms | Industrial measurements |
| Electrical trigger | microseconds | 3D reconstruction, sport |

Even with NTP, keep the check of step 3 switched on. Sooner or later a camera loses its connection with the time server, and nobody notices.

### Where to run what

| Scheme | It is fine if |
|---|---|
| Everything on one server | Few cameras, a good local network |
| Detector near the cameras, map in the centre | Many cameras: numbers travel, not video |
| Everything in the cloud | Almost never live: bandwidth and delay cost too much |

A Full HD video takes 4-8 Mbit per second. Its detections, a few kilobits. The second scheme is the most common.

### When a camera goes off

The system must **know** that it cannot see. "Zero people in hall 3" and "no active camera in hall 3" are two different messages, and confusing them is the most serious mistake of all. Every count carries its coverage: *8 people, 3 cameras out of 4*.

### How it is measured

- **Count**: average error per hall, compared with a few hours counted by hand.
- **IDF1**: how long each person keeps the same identity, across all the cameras together.
- **Transition matrix**: how many people go from hall 1 to hall 2. It is often the only number that interests whoever is paying.

To have the truth you do not need to label everything: two people in an orange vest walking an agreed route give you a test in an afternoon.

### Before following people

Recognising someone from one camera to another, even only by their clothes, is processing of personal data. In Europe you need a legal basis, a notice, short retention times and usually an impact assessment. Biometric identification has much stricter rules. Talk about it **before** writing the code. Often the project can be changed: identifiers that expire every evening, vectors never saved, only totals per hall.

## Where it breaks

- **The floor is not flat.** Stairs, ramps and mezzanines break the homography. Use one zone per level.
- **Hidden feet.** Behind a table the box ends at the knees, and the person moves two metres away on the map. Discard cut boxes, or trust another camera.
- **Uniforms.** Twenty people dressed the same make appearance useless. Position and time are left.
- **Mistakes that propagate.** A swap in the first hall follows the person all day. Keep the uncertainty, and correct when a better clue arrives.
- **A batch waiting for a camera that is off.** Without a time limit, a single broken camera stops the other fifteen.
- **Slow drift.** The bracket gives way by a millimetre a day, and no alarm goes off. Compare with the day of installation, not with yesterday.
- **Calibrating only the centre.** Marks all close together give a homography that is metres off in the corners. Spread them out.

## Key terms

| Term | What it means |
|---|---|
| Stream | A video that arrives continuously |
| Batch across cameras | Frames from different cameras processed together |
| Homography | The 3×3 table that leads from pixels to the metres of a plane |
| NTP, PTP | Protocols for keeping clocks aligned over a network |
| Fusion | Joining the detections of several cameras into one |
| Re-ID | Recognising the same person in different images |
| Embedding | The vector that sums up appearance |
| Transition graph | Which cameras can be reached from which, and in how long |
| GStreamer, DeepStream | Libraries for assembling video processing chains |
| IDF1 | The measure of how long identities stay correct |

## Exercise: From four cameras to a single count

Write the pieces that turn many detections into a single scene.

- **`make_batches`** decides when each batch leaves. *Hint: it leaves when it is full or when the first frame has waited `wait`.*
- **`to_floor`** brings the boxes onto the floor using the point of the feet. *Hint: the bottom centre is `((x1 + x2) / 2, y2)`; after multiplying divide by the third value.*
- **`clock_shift`** finds by how many frames a camera is out of step. *Hint: try each shift and keep the one with the smallest average distance, comparing only the frames present in both.*
- **`fuse`** joins the detections, never two from the same camera.
- **`handover`** matches who leaves and who enters using appearance and time together.
- **`moved_cameras`** flags the cameras that disagree with the others.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 32
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Weighing whoever is close.** In `merge` replace the plain average with one weighted by the distance from the camera. How much does the position improve? *Hint: use 1 divided by the square of the distance as the weight, and compare with `crowd.where(t)`.*
2. **Half a frame.** In step 3 find the shift with a precision better than 0.2 seconds. *Hint: draw a parabola through the three values around the minimum.*
3. **A camera off.** Remove camera D for 20 seconds. What happens to the count and to the identities? *Hint: make `views` return an empty list for it, and add the coverage to the output.*
4. **Live.** Take two phones, film the same room with four tape marks on the floor and join the two videos. *Hint: to align the clocks, clap once at the beginning and look for the peak in the audio.*

**Done when** two real cameras give a single count on a common map, you know by how much their clocks are out of step, an automatic check notices if you move one, and you can say out loud what happens when one goes off.

## Check your understanding

**1. Four cameras with overlapping areas. Why can you not add up the counts?**

- **A.** The detectors count badly
- **B.** The same person is seen by several cameras
- **C.** The cameras have different resolutions

<details>
<summary>Answer</summary>

**B.** You need a common point of view, the map of the floor, where you can recognise that two detections are the same person.

</details>

**2. One camera's clock is 0.7 seconds ahead. What effect does it have on the map?**

- **A.** None, if the videos are smooth
- **B.** Whoever is walking appears almost a metre further on, and is counted twice
- **C.** The image gets darker

<details>
<summary>Answer</summary>

**B.** At 1.3 metres a second, 0.7 seconds are 90 centimetres. With people standing still you do not notice.

</details>

**3. Why process 8 frames together instead of one at a time?**

- **A.** The fixed cost of each call to the GPU is divided by 8
- **B.** The model becomes more accurate
- **C.** You use less memory

<details>
<summary>Answer</summary>

**A.** In our case the GPU goes from 122% to 38% busy, with the same model.

</details>

**4. Between two halls there is a corridor with no cameras. Which clue helps most, besides appearance?**

- **A.** The time it takes to walk through it
- **B.** The height of the camera
- **C.** The number of frames per second

<details>
<summary>Answer</summary>

**A.** Whoever arrives after 5 seconds cannot have walked 40 metres. Combining the two clues you go from 20% to 80%.

</details>

**5. How do you notice that a camera has been hit, without labels?**

- **A.** By looking at whether the image is sharp
- **B.** By comparing its positions with those of the neighbouring cameras
- **C.** You cannot

<details>
<summary>Answer</summary>

**B.** The image stays perfect, but its metres no longer match those of the others.

</details>

## Go deeper

- [NVIDIA DeepStream: nvstreammux](https://docs.nvidia.com/metropolis/deepstream/9.0/text/DS_plugin_gst-nvstreammux.html)
- [GStreamer: introduction](https://gstreamer.freedesktop.org/documentation/application-development/introduction/gstreamer.html)
- [Torchreid: person re-identification](https://github.com/KaiyangZhou/deep-person-reid)

---

[← 31. Depth and point clouds: seeing in three dimensions](../31-depth-3d/README.md) &nbsp;·&nbsp; [33. Sensor fusion: camera, LiDAR, radar and IMU together →](../33-sensor-fusion/README.md)
