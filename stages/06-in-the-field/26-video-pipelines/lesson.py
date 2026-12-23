"""Real-time video pipelines

Queues, dropped frames and temporal rules: from stream to event.
https://futureintelligence.space/academy/paths/computer-vision-engineer/video-pipelines
"""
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
