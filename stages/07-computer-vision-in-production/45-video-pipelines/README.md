[Computer Vision Engineer from scratch](../../../README.md) / [Computer vision in production](../README.md)

# Live video: from cameras to alerts

A real video system must survive months of cameras switching off and networks dropping, and send a single useful alert. You build the pieces a demo lacks: queues, times, zones, rules, reconnection.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/45-video-pipelines/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/video-pipelines)

## Why you need it

You have a detector, a tracker, and a demo that analyses a video file. Everyone applauds. Then the warehouse really installs it:

- after an hour the system reports things that happened twenty minutes before;
- 4,000 "person detected" messages arrive on the manager's phone;
- on Sunday night the router restarts, and on Monday no camera works any more.

The model has nothing to do with it. Everything around it is missing.

Nobody wants to know "person, 0.87" thirty times a second. They want **one** message when someone stays in a forbidden zone for more than five seconds, and they want it at once, even six months from now.

In this lesson you build those pieces. No GPU is needed: they are rules, clocks and queues. It is the part that turns a model into a product, and the one that in interviews sets apart those who have already put a system into operation.

## How it works

### The stages

![From the photos to one useful message](figures/pipeline.en.svg)

*Each stage works on its own and passes the result to the next.*

A network camera sends a compressed stream, usually with a protocol called **RTSP**. **Decoding** turns it into images, which in this field are called **frames**. Then come model and tracking, which you know. The last two stages, rules and alert, are the new ones.

### Queues and delay

Between one stage and the next there is a **queue**, a place where frames wait. If the camera sends 30 per second and the model processes 10, every second 20 pile up. After a minute how old is the frame you are looking at?

$$\text{delay} = 60 \times \left(1 - \frac{10}{30}\right) = 40 \text{ seconds}$$

![Without a limit, the delay grows forever](figures/delay.en.svg)

*With the unlimited queue sooner or later memory runs out too.*

The solution is a queue with **a single place**: when a new frame arrives, the old one is thrown away. It looks like a waste, but live what counts is the image of now.

The opposite holds when you analyse a recorded archive. There nobody is in a hurry and every frame may count: reading is slowed down, and nothing is thrown away. Decide which of the two cases is yours **before** writing the code.

### The time of the shot

Each frame must carry the moment at which it was shot, the **timestamp**. All durations and speeds are computed from there.

![Lost frames falsify every count](figures/clock.en.svg)

*Counting frames works only if they all arrive. They never all arrive.*

### From states to events

The detector gives a **state** for each frame: "the person is there". Whoever receives the alerts needs an **event**: "something has happened". To go from one to the other you need three times:

- **stay:** how long it must last before alerting;
- **tolerance:** which gap can be ignored, because it is a detector error;
- **pause:** how long to keep quiet after an alert.

![Short gaps do not reset the clock, short visits do not count](figures/alarm.en.svg)

*Each small bar is a frame in which the person was seen. The result is a single alert.*

## Build it

### Step 1: the queue

We simulate a camera with 30 frames per second and a model that takes 100 milliseconds. `room` is the number of places in the queue.

```python
import random
from collections import deque
from dataclasses import dataclass, field

def simulate(seconds, camera_fps, model_ms, room):
    """A camera that never stops and a model that is slower. room: how many frames can wait"""
    waiting, free_at, delays, lost = deque(), 0.0, [], 0
    for n in range(int(seconds * camera_fps)):
        now = n / camera_fps
        while waiting and free_at <= now:                        # the model is free: next frame
            shot = waiting.popleft()
            free_at = max(free_at, shot) + model_ms / 1000
            delays.append(free_at - shot)                        # age of the photo at the answer
        if len(waiting) == room:
            waiting.popleft(); lost += 1                         # throw away the oldest one
        waiting.append(now)
    return delays, lost

for name, room in (("no limit", 10**9), ("1 place", 1)):
    delays, lost = simulate(60, 30, 100, room)
    print(f"queue with {name:<9} after a minute the answer is {delays[-1]:5.2f} s old,",
          f"{lost} frames thrown away")
```
```text
queue with no limit  after a minute the answer is 40.03 s old, 0 frames thrown away
queue with 1 place   after a minute the answer is  0.10 s old, 1199 frames thrown away
```

40 seconds against a tenth. Nobody misses the 1,199 discarded frames: 10 per second are left, always fresh.

### Step 2: counting or looking at the clock

A person stays for 10 seconds. The camera should send 10 frames per second, but the network loses some.

```python
random.seed(0)
arrivals, now = [], 0.0
while now < 10:                                                  # a person stays for 10 seconds
    arrivals.append(now)
    now += 0.1 if random.random() < 0.7 else 0.35                # sometimes frames get lost

by_counting = (len(arrivals) - 1) / 10                           # "the camera does 10 a second"
by_clock = arrivals[-1] - arrivals[0]
print(f"real 10 s | counting frames {by_counting:.1f} s | with the clock {by_clock:.1f} s")
```
```text
real 10 s | counting frames 5.0 s | with the clock 10.0 s
```

Counting frames halves the duration, and a speed computed in the same way doubles. A car at 50 an hour becomes one at 100.

### Step 3: inside or outside

Zones are drawn as polygons on the image. To know whether a point is inside there is an old trick: draw a line to the right and count the crossings with the border. **Odd means inside, even outside.** Try it with a finger on a drawing.

```python
def inside(point, zone):
    """Draw a line to the right: if it crosses the border an odd number of times, we are inside"""
    x, y, odd = *point, False
    for (x1, y1), (x2, y2) in zip(zone, zone[1:] + zone[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            odd = not odd
    return odd

def feet(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, y2                                 # where the person touches the ground

zone = [(100, 200), (400, 200), (500, 400), (50, 400)]           # drawn on the floor, in pixels
person = (380, 60, 440, 230)                                     # x1, y1, x2, y2
middle = ((person[0] + person[2]) / 2, (person[1] + person[3]) / 2)
print("center inside:", inside(middle, zone), "| feet inside:", inside(feet(person), zone))
```
```text
center inside: False | feet inside: True
```

![The feet say where a person is, not the center of the box](figures/zone.en.svg)

*The zone is drawn on the floor, so you must use the point that touches the floor.*

### Step 4: the rule

`ZoneAlarm` remembers for each person since when they have been inside (`since`), when they were last seen (`last`) and the last alert. The person's number comes from the tracker.

The second-to-last line deletes whoever has not been seen for a minute. Without it, after a few months the program would have millions of people in memory.

```python
@dataclass
class ZoneAlarm:
    zone: list
    stay: float = 5.0                                            # seconds inside before the alarm
    gap: float = 1.0                                             # shorter absences do not count
    pause: float = 30.0                                          # silence after an alarm
    people: dict = field(default_factory=dict)

    def update(self, now, tracks):
        """tracks: {number of the person: box}. Returns who has just triggered the alarm"""
        alarms = []
        for who, box in tracks.items():
            if not inside(feet(box), self.zone): continue
            p = self.people.setdefault(who, {"since": now, "last": now, "alarm": -1e9})
            if now - p["last"] > self.gap: p["since"] = now      # really left, then came back
            p["last"] = now
            if now - p["since"] >= self.stay and now - p["alarm"] >= self.pause:
                p["alarm"] = now
                alarms.append(who)
        self.people = {w: p for w, p in self.people.items() if now - p["last"] < 60}
        return alarms

random.seed(1)
rule, messages, alarms, now = ZoneAlarm(zone), 0, [], 0.0
while now < 20:
    now += random.choice([0.1, 0.1, 0.1, 0.3])
    tracks = {}
    if random.random() > 0.15:                                 # the detector misses 15% of frames
        tracks[1] = (250 + random.gauss(0, 5), 150, 300, 300)    # stays the whole time
    if 8 < now < 10: tracks[2] = (300, 150, 350, 320)            # just passing through
    messages += len(tracks)
    alarms += [(round(now, 1), who) for who in rule.update(now, tracks)]
print(f"one message per detection: {messages} | with the rule: {alarms}")
```
```text
one message per detection: 114 | with the rule: [(5.3, 1)]
```

From 114 messages to just one, after 5.3 seconds. The second person, who was only crossing, generated nothing.

### Step 5: reconnecting

Cameras switch off and networks drop. The program must retry, but not frantically. It waits one second, then two, then four, up to a maximum of a minute: it is called **exponential backoff**.

```python
def reconnect(back_at, wait=1.0, longest=60.0):
    """The camera is off and comes back after back_at seconds. Double the wait at each failure"""
    now, tries = 0.0, 0
    while True:
        tries += 1
        if now >= back_at: return now, tries
        now += wait
        wait = min(wait * 2, longest)

for name, off in (("a short drop", 3), ("router restarted", 90), ("a whole night", 8 * 3600)):
    now, tries = reconnect(off)
    print(f"{name:<17} {tries:>4} attempts, back {now - off:>4.0f} s after the camera")
```
```text
a short drop         3 attempts, back    0 s after the camera
router restarted     8 attempts, back   33 s after the camera
a whole night      486 attempts, back    3 s after the camera
```

A short interruption is recovered at once, a whole night costs only 486 attempts. And on Monday morning everything works.

### Step 6: how many cameras per GPU

A GPU works better on groups of photos. The times here are examples: 4 fixed milliseconds for each group, plus 1.5 per photo.

```python
def cameras(batch, fixed=4.0, each=1.5, wanted=10):
    """Cameras at 10 photos a second, if a group of photos costs fixed + each * batch ms"""
    return int(1000 / (fixed + each * batch) * batch / wanted)

for batch in (1, 4, 8, 16):
    print(f"groups of {batch:>2}: {cameras(batch):>3} cameras on the same GPU")
```
```text
groups of  1:  18 cameras on the same GPU
groups of  4:  40 cameras on the same GPU
groups of  8:  50 cameras on the same GPU
groups of 16:  57 cameras on the same GPU
```

![Cameras that one GPU can follow](figures/together.en.svg)

*By putting together frames from different cameras, the same GPU follows three times as many.*

Beyond 8 the gain shrinks, while the wait to fill the group grows. Better to set a maximum time: you start when the group is full **or** after 20 milliseconds.

Run it: `python learn.py run 45`.

## In production

### Reading a real stream

For one or two cameras OpenCV is fine. The frame is read in a **separate thread**, that is in a part of the program that runs at the same time as the rest and keeps only the latest one:

```python
import threading, time
import cv2

class Camera(threading.Thread):
    def __init__(self, url):
        super().__init__(daemon=True)
        self.url, self.latest = url, None

    def run(self):
        wait = 1
        while True:
            video = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            while video.isOpened():
                ok, frame = video.read()
                if not ok: break
                self.latest, wait = (time.time(), frame), 1       # overwrite: one place only
            video.release()
            time.sleep(wait); wait = min(wait * 2, 60)
```

The time here is that of arrival, which is an acceptable approximation for many uses. If you must measure speeds or compare different cameras, use the timestamp of the stream and synchronise the clocks with NTP.

### A case, from start to finish

A warehouse wants an alert when someone walks in the forklift lane. The case and the numbers are made up, but the steps are those of a real project.

1. **Writing the rule in words, with those who work there.** "A person on foot in the lane for more than 3 seconds, while a forklift is moving". Without the second part an alert would arrive every time someone crosses an empty lane.
2. **Drawing the zone** on an image from the camera, staying slightly inside the borders: boxes shake by a few pixels, and those who walk next to the lane must not enter it by mistake.
3. **Two weeks in silence.** The system records 61 events. Reviewed with the manager, 38 are real. Of the 23 false ones, 15 come from the same camera, where a reflection on the floor looks like a person.
4. **Correcting the right spot.** 200 photos of that reflection are added to training. The stay goes from 3 to 4 seconds. The false ones fall to 5 in two weeks.
5. **Switching the alerts on**, with an "it was not true" button next to each. Every press becomes an example for the next training.

The model changed just once. Almost all the improvement came from looking at the events, one by one.

### When there are many cameras

With ten or more, decoding becomes the heaviest stage. The tools to handle it:

- **GStreamer** builds the pipeline by connecting ready-made blocks: reception, decoding, resize. It puts to work the decoding circuits of the GPU or of the processor;
- **DeepStream**, by NVIDIA, is based on GStreamer and adds a model with TensorRT, tracking and groups of frames from several cameras, all on the GPU. It is what many ads ask for together with Jetson.

```bash
gst-launch-1.0 rtspsrc location=rtsp://camera/stream latency=100 ! rtph264depay ! h264parse \
  ! avdec_h264 ! videoconvert ! videoscale ! video/x-raw,width=640,height=360 \
  ! queue max-size-buffers=1 leaky=downstream ! fakesink
```

Do you recognise our queue? `max-size-buffers=1 leaky=downstream`: a single place, the old one is thrown away.

The general rule: **keep the frames on the GPU** from start to finish. Copying them back and forth can cost more than the model.

### Checking the cameras, not only the model

A camera that sends nothing generates no errors. It generates silence, which looks like "all quiet".

| What to check | How |
|---|---|
| Is it alive? | Seconds since the last frame |
| Is it late? | Current time minus time of the shot |
| Does it see anything? | Average brightness, image always the same |
| Is it in focus? | Amount of edges in the image |
| Has it been moved? | Comparison with a reference photo |

The last case is the sneakiest: a knock with a broom is enough, and the forbidden zone ends up drawn on the wall.

### If the program itself stops

A system that runs for months sooner or later gets stuck, because of an update, a full disk or an error never seen before. Three simple defences:

- an external **guardian** (systemd, Docker with automatic restart) that starts it again;
- a **heartbeat**: every minute the program tells an external service "I am alive", and the service alerts you if the signal is missing. A stuck program cannot tell you by itself;
- the important **state** saved on disk: zones, alerts already sent, version of the model. So on restart it does not send the same messages again.

### What to keep

The rules on video surveillance must be checked **before** installation, with whoever deals with privacy and, at work, with the workers' representatives. In practice:

- keep the events, not the whole videos;
- save short clips around the event, with an expiry and automatic deletion;
- if you do not need to recognise people, blur faces before saving;
- record who looked at what.

### The number that counts

For those who use the system mAP means nothing. What counts is **false alerts per camera per day** and **real events missed**. With more than a few false alerts a day, after a week nobody looks at them any more.

Before switching the alerts on, run everything silently for two weeks. Review the events with someone who knows the place and adjust the three times. Often you improve more this way than by changing model.

## Where it breaks

- **Hidden queues.** The library that reads the stream has one too. If you read slowly, the delay builds up in there, where you do not see it.
- **A slow camera that blocks the others.** Each stream must have its own thread or process.
- **Different clocks.** Two cameras three seconds apart make the same person appear in two places.
- **Zones drawn at the wrong resolution.** If the model works at 640 and the zone is drawn at 1920, they do not match. Save the polygons as percentages of the image.
- **Identities that change.** When the tracker gives a new number to the same person, the time restarts from zero. Measure how often it happens.
- **Tests only by day and only for an hour.** Dawn, rain, headlights, cobwebs in front of the lens: errors arrive at night.

## Key terms

| Term | What it means |
|---|---|
| Frame | A single image of the video |
| Stream | A flow of frames that keeps arriving |
| RTSP | The protocol most used by network cameras |
| Decoding | Turning compressed data into images |
| Queue | The place where frames wait for the next stage |
| Backpressure | What you do when a stage is slower than the one before |
| Timestamp | The moment at which the frame was shot |
| Event | A fact worth an alert, derived from many frames |
| Exponential backoff | Retrying while waiting twice as long each time |
| DeepStream | NVIDIA's tool for video pipelines on GPU |

## Exercise: The latest frame and an alarm that does not flicker

Two pieces needed in every live video system: a queue with a single place, used by two parts of the program at once, and a switch that does not go on and off ten times a second.

- **`LatestFrame`** is the place where the camera leaves the frames and the model takes them. If a new one arrives, the old one is overwritten and counted as lost. *Hint: `with self._ready:` lets in one part at a time. `notify` wakes whoever is waiting, `wait_for` waits until a condition is true.*
- **`Hysteresis`** switches on when the value stays above a high threshold for a certain time, and off when it stays below a **lower** threshold. Between the two thresholds nothing changes: that is what avoids the flicker. *Hint: remember since when the condition for changing has been true. If it stops being so even once, you start again.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 45
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** The camera sends 25 frames per second, the model processes 20. How much delay is there after an hour with an unlimited queue? *Hint: each second of video costs 1.25 seconds of work.*
2. **Which queue you need.** In step 1 try with 5 and 30 places. What is the delay once it settles? *Hint: look at the last value of `delays` and compare it with places × 0.1.*
3. **Adjusting the times.** In step 4 raise the detector's errors from 15 to 60%. Does the alert still arrive? Which parameter do you change? *Hint: look at how long the longest gaps last.*
4. **A line instead of a zone.** Write a rule that counts who crosses a line, with the direction. *Hint: check which side of the line the feet are on now and before.*

**Done when** you have built with the webcam an alert "you have been at your desk for more than 50 minutes" that works for a whole day, survives three disconnections and gives at most one false alert.

## Check your understanding

**1. The camera sends 30 frames per second and the model processes 10. What do you do in a live surveillance system?**

- **A.** You queue them all
- **B.** You keep only the latest and discard the others
- **C.** You slow the camera down with a sleep

<details>
<summary>Answer</summary>

**B.** With the queue, after a minute you are looking at what happened 40 seconds earlier.

</details>

**2. How do you measure how long a person has been in a zone?**

- **A.** By counting the frames and dividing by 30
- **B.** With the time at which the result arrives
- **C.** With the time at which each frame was shot

<details>
<summary>Answer</summary>

**C.** Frames get lost and the model has variable delays. Only the time of the shot says when it happened.

</details>

**3. Which point of the box do you use to know whether a person is in a zone drawn on the ground?**

- **A.** The bottom middle point, where the feet are
- **B.** The center of the box
- **C.** The top left corner

<details>
<summary>Answer</summary>

**A.** The center is in mid-air: seen from the camera it falls further away than where the person really is.

</details>

**4. The detector loses the person for half a second. Why must the rule not reset the time?**

- **A.** Because otherwise it would use more memory
- **B.** Because short gaps are almost always detector errors, and the alert would never fire
- **C.** Because the law forbids it

<details>
<summary>Answer</summary>

**B.** A gap is accepted up to a certain length, and only beyond it is the person considered gone.

</details>

**5. Why double the wait at each attempt to reconnect?**

- **A.** So as not to flood a struggling network with requests, while still recovering quickly after a short interruption
- **B.** Because cameras require it
- **C.** To make the hard disk last longer

<details>
<summary>Answer</summary>

**A.** With a hundred cameras retrying ten times a second, the network never recovers.

</details>

## Go deeper

- [Supervision: computer vision utilities](https://supervision.roboflow.com/latest/)
- [GStreamer documentation](https://gstreamer.freedesktop.org/documentation/)
- [NVIDIA DeepStream](https://docs.nvidia.com/metropolis/deepstream/dev-guide/)

---

[← 44. C++ for computer vision: what you really need](../44-cpp-for-vision/README.md) &nbsp;·&nbsp; [46. Model serving: making a model available to an app →](../46-model-serving/README.md)
