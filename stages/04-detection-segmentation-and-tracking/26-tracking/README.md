[Computer Vision Engineer from scratch](../../../README.md) / [Detection, segmentation and tracking](../README.md)

# Tracking: following objects in a video

A detector sees each frame as if it were the first. You build a tracker that predicts where each person will be, recognises them after an occlusion and really counts who goes by.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/26-tracking/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/tracking)

## Why you need it

A shop wants to know how many people come in. You have an excellent detector: it finds everyone on each frame. In an hour of video it gave 180,000 boxes. How many people is that?

You do not know. A detector sees each frame as if it were the first, without memory. The same person, standing in front of a shelf for ten seconds, produces 250 boxes.

![The detector sees two boxes, not the same two people](figures/problem.en.svg)

*When they separate, who went right and who went left?*

**Tracking** gives each object a number, which stays the same for the whole video. With that number you can count who goes by, measure speeds, notice that a bag has not moved for ten minutes, draw the paths in a warehouse.

In this lesson you build a complete tracker in about a hundred lines. You try it in a corridor where two people cross behind a pillar, with a detector that loses one now and then and invents boxes. Without tracking done well, 40 people become 308. With yours, 40.

## How it works

### Three moves

Almost all trackers use the boxes of a detector and repeat three steps at every frame. It is called *tracking-by-detection*.

![The three moves of a tracker](figures/cycle.en.svg)

*A track is an object followed over time, with its number and its estimated position.*

### Predicting: the Kalman filter

You see a car at kilometre 10, a second later at kilometre 10.02. It enters a tunnel. Where will it be after five seconds? You can say it without seeing it, because you have understood its speed.

The **Kalman filter** does this reasoning with numbers. For each object it keeps two things, position and speed, and for each a **doubt**, that is how wrong it could be. The prediction is simple:

$$\text{new position} = \text{position} + \text{speed}$$

Then the detector's box arrives, shaking by a few pixels. Whom to believe, the prediction or the box? The filter takes a weighted average:

$$\text{estimate} = \text{prediction} + K \times (\text{box} - \text{prediction})$$

$K$ is a number between 0 and 1, the **trust in the box**:

$$K = \frac{\text{doubt of the prediction}}{\text{doubt of the prediction} + \text{noise of the detector}}$$

If the prediction is uncertain, $K$ gets close to 1 and you follow the box. If the detector is noisy, $K$ gets close to 0 and you follow the movement.

A sum by hand: the prediction is 40 with doubt 4, the detector's noise is 4, the box says 44. Then $K = 4 / 8 = 0.5$ and the estimate is $40 + 0.5 \times 4 = 42$. They are equally reliable, so you go halfway.

![With no boxes the estimate goes on, and the doubt grows](figures/kalman.en.svg)

*The light blue band is the doubt. Behind the pillar it widens, with the first box it narrows.*

The growing doubt is the cleverest part. When the object reappears, the filter knows it is unsure and relies on the box at once.

### Matching: who is who?

Now you have the predicted positions of the tracks and the boxes of the new frame. Which box belongs to which track? You compute the IoU between each track and each box and look for the best matching.

Taking the maximum one track at a time does not work:

![Track A takes the box that B needed](figures/matching.en.svg)

*On the left A chooses first and leaves B with a box that has nothing to do with it.*

You need the combination with the highest **total**. With 10 tracks and 10 boxes the combinations are more than 3 million, but the **Hungarian algorithm** finds the best one without trying them all. In Python it is one line: `linear_sum_assignment` from SciPy.

### Updating: who is born and who disappears

- **Matched track:** it is updated with the box.
- **Box without a track:** perhaps it is a new person, perhaps a false alarm. A track **on trial** is born, which becomes official only after three boxes.
- **Track without a box:** perhaps it is behind a pillar. It is kept alive, still predicting, for a certain number of frames. It is the **patience** of the tracker.

## Build it

### Step 1: the corridor

Two people walk towards each other. The detector loses one in 15% of the frames, its boxes shake, sometimes it invents, and for 8 frames the second person is hidden by a pillar just as they cross.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

def iou(a, b):
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(-1)
    area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return shared / (area(a)[:, None] + area(b)[None] - shared)

def video(seed, frames=80):
    """Two people cross in a corridor: for each frame the real boxes and what the detector sees"""
    rng = np.random.default_rng(seed)
    for f in range(frames):
        centre = np.array([[20 + 4 * f, 50 + 0.5 * f], [340 - 4 * f, 80]])
        real = np.c_[centre - 15, centre + 15].astype(float)
        seen = [b + rng.normal(0, 1.5, 4) for k, b in enumerate(real)      # boxes shake
                if rng.random() > 0.15 and not (k == 1 and 36 <= f < 44)]  # misses, a pillar
        if rng.random() < 0.2:                                             # false alarms
            c = rng.uniform(0, 350, 2); seen.append(np.r_[c, c + 30])
        yield real, np.array(seen).reshape(-1, 4)

for f, (real, seen) in enumerate(video(0)):
    if f in (10, 38, 60): print(f"frame {f}: {len(real)} people, {len(seen)} boxes")
```
```text
frame 10: 2 people, 1 boxes
frame 38: 2 people, 1 boxes
frame 60: 2 people, 3 boxes
```

### Step 2: matching all together

The numbers of the drawing above. SciPy looks for the lowest **cost**, so we pass it the overlaps with a minus sign.

```python
table = np.array([[0.60, 0.55],                                  # track A with boxes 1 and 2
                  [0.50, 0.05]])                                 # track B with boxes 1 and 2

free, greedy = {0, 1}, []
for track in range(2):                                           # each takes the best one left
    box = max(free, key=lambda b: table[track, b])
    free.remove(box); greedy.append((track, box))
best = np.transpose(linear_sum_assignment(-table)).tolist()
for name, pairs in (("one at a time", greedy), ("all together", best)):
    who = " ".join(f"{'AB'[t]}-{b + 1}" for t, b in pairs)
    print(f"{name:<14} {who} | total overlap {sum(table[t, b] for t, b in pairs):.2f}")
```
```text
one at a time  A-1 B-2 | total overlap 0.65
all together   A-2 B-1 | total overlap 1.05
```

### Step 3: the Kalman filter

We work on a single coordinate. `P` is the doubt: a 2 × 2 table, because the error on position and the one on speed are linked. At the start the speed has doubt 100, that is "I have no idea". `Q` adds a bit of doubt at every frame, because people can change pace.

```python
class Kalman:
    """Where is it, how fast is it going, and how sure am I of both"""
    def __init__(self, z, noise=4.0, change=0.05):
        self.x = np.array([z, 0.0])                              # position and speed
        self.P = np.diag([noise, 100.0])                         # doubt: the speed is unknown
        self.F = np.array([[1.0, 1.0], [0.0, 1.0]])              # new position = position + speed
        self.Q, self.noise = change * np.eye(2), noise

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q             # doubt grows

    def update(self, z):
        trust = self.P[:, 0] / (self.P[0, 0] + self.noise)       # between 0 and 1 for position
        self.x = self.x + trust * (z - self.x[0])
        self.P = self.P - np.outer(trust, self.P[0])             # doubt shrinks
        return trust[0]

rng, k = np.random.default_rng(3), None
for f in range(14):
    truth, z = 10 + 4 * f, 10 + 4 * f + rng.normal(0, 2)
    if k is None: k = Kalman(z); continue
    k.predict()
    if f in (8, 9, 10, 11):                                      # hidden behind a pillar
        print(f"frame {f:>2}: real {truth}, guess {k.x[0]:.1f} +/- {k.P[0, 0] ** 0.5:.1f}")
        continue
    trust = k.update(z)
    if f in (1, 3, 7, 12):
        print(f"frame {f:>2}: real {truth}, seen {z:5.1f}, estimate {k.x[0]:5.1f}",
              f"speed {k.x[1]:.1f}, trust in the box {trust:.0%}")
```
```text
frame  1: real 14, seen   8.9, estimate   9.1 speed -4.8, trust in the box 96%
frame  3: real 22, seen  20.9, estimate  20.2 speed 3.0, trust in the box 70%
frame  7: real 38, seen  37.5, estimate  35.9 speed 3.7, trust in the box 45%
frame  8: real 42, guess 39.6 +/- 1.7
frame  9: real 46, guess 43.3 +/- 2.2
frame 10: real 50, guess 47.0 +/- 2.6
frame 11: real 54, guess 50.7 +/- 3.2
frame 12: real 58, seen  57.4, estimate  56.8 speed 4.1, trust in the box 78%
```

Read the last column. At the start the filter trusts the box at 96%, because it knows nothing. After seven frames it drops to 45%. It comes out from the pillar and rises to 78%. Nobody told it: it comes from the sums on the doubt. And the speed, which no box contains, has become 4.1: the real one is 4.

### Step 4: the tracker

`Track` has two filters, one for x and one for y. `Tracker.step` makes the three moves.

```python
class Track:
    def __init__(self, id, box):
        self.id, self.lost, self.hits, self.size = id, 0, 1, box[2:] - box[:2]
        self.axes = [Kalman(c) for c in (box[:2] + box[2:]) / 2]     # one filter for x, one for y

    @property
    def box(self):
        c = np.array([k.x[0] for k in self.axes])
        return np.r_[c - self.size / 2, c + self.size / 2]

    def update(self, box):
        for k, c in zip(self.axes, (box[:2] + box[2:]) / 2): k.update(c)
        self.size = 0.8 * self.size + 0.2 * (box[2:] - box[:2])
        self.lost, self.hits = 0, self.hits + 1

class Tracker:
    def __init__(self, motion=True, patience=15, confirm=3, minimum=0.15):
        self.tracks, self.next = [], 1
        self.motion, self.patience, self.confirm, self.minimum = motion, patience, confirm, minimum

    def step(self, boxes):
        for t in self.tracks:                                    # 1. where should each one be?
            t.lost += 1
            if self.motion:
                for k in t.axes: k.predict()
        taken = set()
        if self.tracks and len(boxes):                           # 2. who is who?
            table = iou(np.stack([t.box for t in self.tracks]), boxes)
            for i, j in zip(*linear_sum_assignment(-table)):
                if table[i, j] >= self.minimum:
                    self.tracks[i].update(boxes[j]); taken.add(j)
        for j in set(range(len(boxes))) - taken:                 # 3. new ones and lost ones
            self.tracks.append(Track(self.next, boxes[j])); self.next += 1
        self.tracks = [t for t in self.tracks
                       if t.lost <= (self.patience if t.hits >= self.confirm else 1)]
        return {t.id: t.box for t in self.tracks if t.hits >= self.confirm}

tracker = Tracker()
for f, (real, seen) in enumerate(video(0)):
    out = tracker.step(seen)
    if f in (1, 2, 30, 42, 60): print(f"frame {f:>2}: {len(seen)} boxes, tracks {sorted(out)}")
```
```text
frame  1: 1 boxes, tracks []
frame  2: 2 boxes, tracks [2]
frame 30: 2 boxes, tracks [1, 2]
frame 42: 1 boxes, tracks [1, 2]
frame 60: 3 boxes, tracks [1, 2]
```

At frame 42 the detector sees only one person, but there are still two tracks. At frame 60 there are three boxes, and the false alarm does not become a person.

### Step 5: what is really needed

We remove the pieces one at a time and try on 20 videos. We count how many times a person changes number.

```python
def score(videos=20, **settings):
    changes = covered = 0
    for seed in range(videos):
        tracker, last = Tracker(**settings), {}
        for real, seen in video(seed):
            out = tracker.step(seen)
            if not out: continue
            table, who = iou(real, np.stack(list(out.values()))), list(out)
            for person in range(2):
                if table[person].max() < 0.3: continue
                now = who[table[person].argmax()]
                covered += 1
                changes += last.get(person, now) != now          # same person, another number
                last[person] = now
    return changes / videos, covered / (videos * 160)

for name, settings in (("no motion, no patience", dict(motion=False, patience=1)),
                       ("only patience", dict(motion=False)), ("motion and patience", {})):
    changes, covered = score(**settings)
    print(f"{name:<24} identity changes per video {changes:.1f} | people followed {covered:.0%}")
```
```text
no motion, no patience   identity changes per video 14.2 | people followed 53%
only patience            identity changes per video 14.4 | people followed 55%
motion and patience      identity changes per video 0.1 | people followed 97%
```

![Position over time: every colour is an identity](figures/identities.en.svg)

*One video of the twenty. On the left each missing box breaks the track.*

The middle row is surprising: patience **alone** does not help. If you wait without predicting, the track stays where it was and when the person reappears they are already far away. It is the two things together that work.

### Step 6: counting people

Two ways: counting the numbers assigned, or counting how many tracks cross a line.

```python
def entrances(line=180, **settings):
    """Count people in two ways: how many ids were given, how many tracks cross a line"""
    ids = crossings = 0
    for seed in range(20):
        tracker, side = Tracker(**settings), {}
        for _, seen in video(seed):
            for i, box in tracker.step(seen).items():
                x = (box[0] + box[2]) / 2
                if abs(x - line) < 5: continue                   # too close to say
                now = x > line
                crossings += side.get(i, now) != now
                side[i] = now
        ids += len(side)
    return ids, crossings

for name, settings in (("no motion, no patience", dict(motion=False, patience=1)),
                       ("motion and patience", {})):
    ids, crossings = entrances(**settings)
    print(f"{name:<24} real people 40 | ids given {ids} | line crossings {crossings}")
```
```text
no motion, no patience   real people 40 | ids given 308 | line crossings 1
motion and patience      real people 40 | ids given 40 | line crossings 40
```

![Counting identities counts the mistakes of the tracker](figures/crossing.en.svg)

*The line is halfway down the corridor, exactly where people cross.*

With the weak tracker the ids are 308, eight times too many. The line fails too, because the tracks are too short to cross it. With the complete one both counts are right. In a real, messier video there will always be more ids than people: **count the crossings**. The 5-pixel band in which no decision is made avoids counting ten times someone who stops right on the line.

Run it: `python learn.py run 26`.

## In production

### Do not start from scratch

Your tracker is a version of **SORT**, a 2016 method still used as a reference. In a project a library is better:

```python
import cv2
import supervision as sv
from rfdetr import RFDETRMedium
from trackers import ByteTrackTracker

model, tracker = RFDETRMedium(), ByteTrackTracker()
line = sv.LineZone(start=sv.Point(0, 400), end=sv.Point(1280, 400))
video = cv2.VideoCapture("entrance.mp4")
while True:
    ok, frame = video.read()
    if not ok: break
    boxes = model.predict(frame[:, :, ::-1].copy(), threshold=0.1)     # keep the doubtful ones
    line.trigger(tracker.update(boxes))
print(line.in_count, line.out_count)
```

| Method | Extra idea | When |
|---|---|---|
| **SORT** | None: Kalman and Hungarian algorithm | Orderly scenes |
| **ByteTrack** | A second round with the uncertain boxes | The recommended starting point |
| **OC-SORT** | After an occlusion it corrects the estimated movement | Sudden movements, dance, sport |
| **BoT-SORT**, **DeepSORT** | They also compare appearance | Objects that leave and come back |

ByteTrack's idea deserves two lines. A half-hidden person is often found, but with confidence 0.3, and that box is usually thrown away. ByteTrack first matches the confident boxes, then tries the uncertain ones **only on the tracks left without a box**. A false alarm is almost never exactly where a track is expected. You will write it in the exercise of the repo.

### Tuning the tracker

A few parameters do almost everything. Change one at a time, looking at the same video:

| Parameter | If it is too low | If it is too high |
|---|---|---|
| Patience | Tracks break at every occlusion | An old track attaches itself to another person |
| Boxes to confirm | False alarms become people | Those who go by quickly are not counted |
| Minimum IoU | Wrong matches between people close together | Those who move fast are lost |

Patience should be thought of in **seconds**: 15 frames are half a second at 30 frames per second, and three seconds at 5.

### From the track to the measure

With a stable track the other measures come almost for free:

- **speed**: take two positions a second apart, turn them into metres with the homography from the lesson on geometry, and divide by the real time;
- **dwell time**: how many seconds a track stays inside an area;
- **paths**: the sequence of positions, useful to understand how people move in a shop;
- **more solid alarms**: warn only if the object stays in the area for two seconds. A false alarm of the detector almost always lasts a single frame.

For positions and speeds use the **centre of the bottom side** of the box, that is the feet or the wheels. The centre of the box is in mid-air and the homography only holds for the plane of the road.

### Recognising by appearance

If a person leaves the frame and comes back after a minute, position does not help. You use **re-identification**: a network turns each crop into a vector, and crops of the same person have nearby vectors.

With people, stop before the technique. Recognising someone from one camera to another processes personal data and, depending on the use, biometric data: in Europe the GDPR and the AI Act set serious limits. To count entrances it is not needed. If you do not need it, do not build it.

### When the camera moves

On a drone or in a car everything moves together and the prediction is wrong for everyone. First you estimate the movement of the background between two frames and subtract it. Many libraries call it *camera motion compensation*.

### How it is measured

- **IDF1**: for how much of the video each object had the right number.
- **HOTA**: joins the quality of the boxes and that of the identities. It is the most used measure today.
- **MOTA**: older, it looks mainly at the detector.

And the most important: **counted by you by hand on ten minutes of video**, compared with the number from the system.

Almost always, if tracking goes badly, the detector is to blame. Before changing algorithm look at how many boxes are missing.

## Where it breaks

- **Few frames per second.** If between two frames the object moves more than its own width, IoU is zero and matching fails. Analyse more frames or widen the boxes for the comparison.
- **Time counted in frames.** If the stream drops some, speeds are wrong. Use the capture time of each frame.
- **Infinite patience.** A track lost for a minute ends up attaching itself to another person. A few seconds are usually enough.
- **Detector threshold too high.** If you throw away the uncertain boxes before the tracker, ByteTrack cannot rescue them.
- **One tracker for several cameras.** The tracks get mixed. You need one `Tracker` object for each video.
- **A line at the edge of the image.** There the boxes are cut off and the tracks newly born. Put it where people are already clearly visible.

## Key terms

| Term | What it means |
|---|---|
| Track | An object followed over time, with its number |
| Id | The number that identifies a track |
| Kalman filter | A method that joins prediction and measurement according to doubt |
| Trust (*gain*) | How much the estimate moves towards the box just seen |
| Hungarian algorithm | Finds the matching with the best total |
| Occlusion | An object hidden by something else |
| Patience | For how many frames a track is kept alive without a box |
| Identity switch | A person who changes number during the video |
| ByteTrack | A tracker that rescues the uncertain boxes |
| Re-identification | Recognising the same subject by appearance |

## Exercise: Count who passes, even when hard to see

Counting the numbers assigned by the tracker means counting its mistakes too. It is more reliable to count who crosses a line. You also recover the objects the detector sees with little confidence, as ByteTrack does.

- **`match`** finds the best pairing between tracks and boxes, and discards pairs that are too different. *Hint: `linear_sum_assignment` looks for the lowest cost, so pass it the similarity with a minus sign.*
- **`two_rounds`** does two rounds. In the first it uses only the confident boxes; in the second it tries to pair the remaining tracks with the uncertain ones. An uncertain box can extend a track, never start one. *Hint: mind the indices. After choosing a subset of the columns, column 0 is no longer box 0.*
- **`LineCounter`** counts the crossings in both directions. Someone standing on the line must not be counted ten times, so there is a margin: as long as they are too close, they stay on the side they were on. *Hint: remember for each object the last certain side (+1 or −1), and count when it changes.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 26
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** The prediction is 100 with doubt 12, the detector's noise is 4, the box says 108. What is the estimate? *Hint: first compute K, then the weighted average formula.*
2. **How much patience?** Try `patience` at 3, 8, 15 and 60. From which value on do the switches disappear? *Hint: the pillar hides a person for 8 frames, and then the detector can lose them again.*
3. **A person who stops.** Change `video` so that the first person stops for ten frames halfway down the corridor. Does the tracker cope? *Hint: try raising `change` in the filter.*
4. **Entries and exits.** Make `entrances` return two counts, one per direction. *Hint: look at whether `now` is true or false when it changes.*

**Done when** you count the vehicles in both directions in a public road video, the error against your ten-minute manual count is below 5%, and you have written what the remaining errors depend on.

## Check your understanding

**1. Why not match each track to the nearest box, one at a time?**

- **A.** Because the first tracks can take the box another one needed
- **B.** Because it is too slow
- **C.** Because it needs a GPU

<details>
<summary>Answer</summary>

**A.** The matching must be decided all together, looking for the best total. The Hungarian algorithm does it.

</details>

**2. A person is not seen for 5 frames. What does a good tracker do?**

- **A.** Deletes them at once
- **B.** Gives them a new number
- **C.** Predicts where they are and waits a while

<details>
<summary>Answer</summary>

**C.** Short occlusions are normal. The track is deleted only after a certain number of frames without a box.

</details>

**3. In the Kalman filter the detector is very imprecise. What happens?**

- **A.** The filter trusts the boxes more
- **B.** The filter trusts its own prediction more
- **C.** The filter stops working

<details>
<summary>Answer</summary>

**B.** The trust in the box depends on comparing the filter's doubt with the detector's noise.

</details>

**4. You want to know how many people entered a shop. What do you count?**

- **A.** The boxes in all the frames
- **B.** The highest id number
- **C.** The tracks that cross a line at the door

<details>
<summary>Answer</summary>

**C.** Each lost identity creates a new id, that is a ghost visitor. Crossing the line is much more robust.

</details>

**5. You analyse one frame per second and the tracker loses everyone. Why?**

- **A.** Between one frame and the next people move more than their own width, and the boxes do not overlap
- **B.** The detector is too slow
- **C.** It needs more classes

<details>
<summary>Answer</summary>

**A.** With zero IoU there is nothing on which to base the matching. You need more frames, or also people's appearance.

</details>

## Go deeper

- [Simple Online and Realtime Tracking (SORT)](https://arxiv.org/abs/1602.00763)
- [ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864)
- [Trackers: a library with SORT, ByteTrack and OC-SORT](https://github.com/roboflow/trackers)

---

[← 25. Segmentation: an answer for every pixel](../25-segmentation/README.md) &nbsp;·&nbsp; [27. Finding defects with few defective photos →](../27-visual-anomaly/README.md)
