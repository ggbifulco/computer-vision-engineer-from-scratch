"""Live video: from cameras to alerts

A real video system must survive months of cameras switching off and networks dropping, and send a single useful alert. You build the pieces a demo lacks: queues, times, zones, rules, reconnection.
https://futureintelligence.space/academy/paths/computer-vision-engineer/video-pipelines
"""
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

random.seed(0)
arrivals, now = [], 0.0
while now < 10:                                                  # a person stays for 10 seconds
    arrivals.append(now)
    now += 0.1 if random.random() < 0.7 else 0.35                # sometimes frames get lost

by_counting = (len(arrivals) - 1) / 10                           # "the camera does 10 a second"
by_clock = arrivals[-1] - arrivals[0]
print(f"real 10 s | counting frames {by_counting:.1f} s | with the clock {by_clock:.1f} s")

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

def cameras(batch, fixed=4.0, each=1.5, wanted=10):
    """Cameras at 10 photos a second, if a group of photos costs fixed + each * batch ms"""
    return int(1000 / (fixed + each * batch) * batch / wanted)

for batch in (1, 4, 8, 16):
    print(f"groups of {batch:>2}: {cameras(batch):>3} cameras on the same GPU")
