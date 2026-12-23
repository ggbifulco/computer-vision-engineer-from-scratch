[Computer Vision Engineer from scratch](../../../README.md) / [In the field](../README.md)

# Real-time video pipelines

Queues, dropped frames and temporal rules: from stream to event.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/26-video-pipelines/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/video-pipelines)

## Why you need it

A demo analyses a file. A real system takes twelve streams for months, with unstable networks and cameras that go dark. And nobody wants "person, 0.87" thirty times a second: they want **one** message when someone stays in a restricted zone for over five seconds.

## How it works

The pipeline has separate stages connected by small queues: **capture → decode → model → tracking → rules → events**. Three principles:

- **Backpressure**: if a stage is slow, old frames are dropped. For live monitoring freshness beats completeness; for analysing an archive it is the opposite.
- **Capture time**: each frame carries the moment it was taken. Durations and speeds come from that, never from counting frames.
- **From states to events**: temporal rules (persistence, hysteresis, cooldown after an alarm) turn noisy signals into a few reliable events.

## Build it

First the delay with an unbounded queue and with a single-slot one. Then a zone rule with hysteresis on a noisy signal.

```python
from collections import deque
from dataclasses import dataclass
import random
random.seed(0)

def simulate(seconds, camera_fps, model_ms, queue_size):
    q, busy_until, delays, dropped = deque(maxlen=queue_size), 0.0, [], 0
    for n in range(int(seconds * camera_fps)):
        t = n / camera_fps
        while q and busy_until <= t:                                   # the model is free: take a frame
            shot = q.popleft(); start = max(busy_until, shot)
            busy_until = start + model_ms / 1000; delays.append(busy_until - shot)
        if queue_size and len(q) == queue_size: dropped += 1           # deque(maxlen) discards the oldest
        q.append(t)
    return delays[-1], dropped

for size in (None, 1):
    delay, dropped = simulate(60, 30, 100, size)
    print(f"queue={str(size):4s} after one minute the result is {delay:5.2f} s old, frames dropped {dropped}")

def inside(point, polygon):                                            # ray casting
    x, y = point; odd = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1: odd = not odd
    return odd

@dataclass
class ZoneAlarm:
    polygon: list
    dwell: float = 5.0           # seconds inside before the alarm
    grace: float = 1.0           # a gap shorter than this does not reset the clock
    cooldown: float = 30.0       # silence after an alarm for the same track
    def __post_init__(self): self.state = {}
    def update(self, t, tracks):                                       # tracks: {id: ground contact point}
        events = []
        for i, p in tracks.items():
            if not inside(p, self.polygon): continue
            s = self.state.setdefault(i, dict(since=t, last=t, alarm=-1e9))
            if t - s["last"] > self.grace: s["since"] = t              # really left and came back
            s["last"] = t
            if t - s["since"] >= self.dwell and t - s["alarm"] >= self.cooldown:
                s["alarm"] = t; events.append((round(t, 1), i))
        self.state = {i: s for i, s in self.state.items() if t - s["last"] < 60}    # forget: no memory leak
        return events

zone = [(0, 0), (100, 0), (100, 100), (0, 100)]
alarm, naive, events, t = ZoneAlarm(zone), 0, [], 0.0
while t < 20:
    t += random.choice([.1, .1, .1, .3])                               # irregular arrival, as in real life
    tracks = {}
    if random.random() > .15: tracks[1] = (50 + random.gauss(0, 5), 50)             # stays, detector blinks
    if 8 < t < 10: tracks[2] = (50, 20)                                             # just passing through
    naive += len(tracks); events += alarm.update(t, tracks)
print(f"one message per detection: {naive}; with the rule: {events}")
```

Run it: `python learn.py run 26`. On a laptop CPU it prints (times will differ):

```text
queue=None after one minute the result is 40.03 s old, frames dropped 0
queue=1    after one minute the result is  0.10 s old, frames dropped 1199
one message per detection: 119; with the rule: [(5.4, 1)]
```

## In production

Decode in hardware (NVDEC, VAAPI) and keep frames on the GPU: copies back and forth cost more than the model. For many streams group frames from different cameras in one batch. Monitor each camera: last frame received, delay, black, blurred or shifted image. Keep only what is needed: short clips around events, with an expiry. Check video surveillance rules **before** installing.

## Where it breaks

- **No reconnection.** RTSP streams drop. Without retries with increasing waits, the system dies on a Sunday.
- **Hidden buffers.** The capture library has its own queue too: read in a dedicated process and keep the latest.
- **One slow camera blocks all.** Isolate streams from each other.

## Exercise: The latest frame, a calm alarm

Build the two pieces that make live video work: a slot shared between threads that always holds the most recent frame, and an alarm with two thresholds that does not flicker when the score hovers around one of them.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 26
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

With your webcam build a "you have been at your desk for over 50 minutes" alert. **Done when** it runs for a full day, survives three webcam disconnections and gives at most one false alert.

## Check your understanding

**1. The model handles 10 fps, the camera sends 30. What do you do?**

- **A.** Queue them all
- **B.** Drop old frames and always process the latest
- **C.** Lower the brightness

<details>
<summary>Answer</summary>

**B.** With an unbounded queue, after one minute you are watching 40 seconds ago.

</details>

**2. An alarm keeps switching on and off. Remedy?**

- **A.** A larger model
- **B.** More cameras
- **C.** Minimum persistence and two different thresholds to enter and leave

<details>
<summary>Answer</summary>

**C.** Hysteresis stops noise around one threshold from generating events.

</details>

## Go deeper

- [Supervision: computer vision utilities](https://supervision.roboflow.com/latest/)
- [GStreamer documentation](https://gstreamer.freedesktop.org/documentation/)
- [NVIDIA DeepStream](https://docs.nvidia.com/metropolis/deepstream/dev-guide/)

---

[← 25. From GPU to device: ONNX and edge](../25-onnx-edge/README.md) &nbsp;·&nbsp; [27. Drift: noticing the world has changed →](../27-drift-monitoring/README.md)
