"""Designing a computer vision system, from the lens to the interview

The model is a quarter of the work. You design the quality control of a line making ten jars a second: optics, timing, a threshold in euros, evidence, bandwidth, ageing lights. Then two interview cases.
https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-system-design
"""
import numpy as np

def optics(width_mm, defect_mm, speed, pixels_on_defect=4, blur_pixels=1):
    """Which camera do we need? width of the scene, smallest defect, speed in mm per second"""
    mm = defect_mm / pixels_on_defect                            # one pixel, on the object
    return {"pixels across": width_mm / mm, "millimetres per pixel": mm,
            "longest exposure, millionths of a second": blur_pixels * mm / speed * 1e6}

for name, defect in (("a dent, 2 mm", 2), ("a scratch, 0.4 mm", 0.4), ("a crack, 0.1 mm", 0.1)):
    o = optics(width_mm=120, defect_mm=defect, speed=1500)
    print(f"{name:20} {o['pixels across']:5.0f} pixels across, "
          f"exposure under {o['longest exposure, millionths of a second']:.0f} microseconds")

rng = np.random.default_rng(0)
# milliseconds: usual value and spread
PARTS = {"photo and transfer": (12, 0.05), "crop and resize": (4, 0.2), "network": (18, 0.1),
         "decision and signal": (3, 0.2)}
room = 300 / 1500 * 1000                                         # 300 mm between camera and ejector
def total(extra=None, n=200_000):
    t = sum(m * np.exp(rng.normal(0, s, n)) for m, s in PARTS.values())
    return t if extra is None else t + extra[0] * np.exp(rng.normal(0, extra[1], n))

DAY = 10 * 16 * 3600                                             # ten jars a second, two shifts
for name, extra in (("on the line", None), ("in the cloud", (45, 0.55))):
    t = total(extra); late = (t > room).mean() * DAY
    print(f"{name}: half within {np.median(t):.0f} ms, 99.9% within {np.quantile(t, 0.999):.0f}, "
          f"late jars a day: {late:,.0f}")

def day(caught, false_alarm, bad_share=1 / 2000, jar=0.60, complaint=90.0):
    """Euros lost in a day. caught: share of bad jars found; false_alarm: of good ones lost"""
    bad = DAY * bad_share
    return {"good jars thrown away": (DAY - bad) * false_alarm, "bad jars sold": bad * (1 - caught),
            "euros": (DAY - bad) * false_alarm * jar + bad * (1 - caught) * complaint}

good, bad = rng.normal(0, 1, 2_000_000), rng.normal(4.2, 1.2, 100_000)       # the scores of a model
cuts = np.linspace(1, 5, 81)
cost = [day((bad > c).mean(), (good > c).mean())["euros"] for c in cuts]
best = cuts[int(np.argmin(cost))]
for name, c in (("catching 99%", np.quantile(bad, 0.01)), ("the cheapest", best)):
    d = day((bad > c).mean(), (good > c).mean())
    print(f"{name}: caught {(bad > c).mean():.1%}, good thrown {d['good jars thrown away']:,.0f}, "
          f"bad sold {d['bad jars sold']:.0f}, {d['euros']:,.0f} euros a day")

def two_looks(first, second):
    """The first threshold picks the suspects; a second photo, with another light, decides"""
    g2, b2 = good * 0.3 + rng.normal(0, 0.95, len(good)), bad * 0.3 + rng.normal(3.0, 1.1, len(bad))
    d = day(((bad > first) & (b2 > second)).mean(), ((good > first) & (g2 > second)).mean())
    return d["euros"], (good > first).mean() * DAY, d

grid = [(two_looks(a, b), a, b) for a in np.arange(1.0, 3, 0.25) for b in np.arange(0.5, 3.5, 0.25)]
(euros, suspects, d), a, b = min(grid, key=lambda g: g[0][0])
print(f"one look: {min(cost):,.0f} euros a day; two looks: {euros:,.0f}")
print(f"second look at {suspects:,.0f} jars a day ({suspects / DAY:.0%}), "
      f"thrown away {d['good jars thrown away']:,.0f}, bad sold {d['bad jars sold']:.0f}")

def proof(misses, n, z=1.96):
    """The worst miss rate still compatible with what we saw (Wilson interval)"""
    p = misses / n; m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (p + z * z / (2 * n) + m) / (1 + z * z / n)

for n, misses in ((30, 0), (100, 1), (400, 4), (2000, 20)):
    print(f"{misses:2} missed out of {n:4} bad jars: the true rate could be {proof(misses, n):.1%}")
print(f"bad jars in a day: {DAY / 2000:.0f}; of the rarest kind, 1 in 100: {DAY / 2000 / 100:.1f}")

def plant(lines, cameras=4, fps=10, megabytes=5.0, store=0.01, days=90):
    """Moving and keeping images. store: share of the images worth keeping"""
    flow = lines * cameras * fps * megabytes                     # megabytes per second
    day_tb = flow * 16 * 3600 / 1e6
    return flow * 8 / 1000, day_tb, day_tb * store * days

for n in (1, 8):
    gbit, tb, kept = plant(n)
    print(f"{n} lines: {gbit:.1f} gigabit a second, {tb:.0f} TB a day; 1% for 90 days: {kept:.0f}")

def lamp(days=60, fall=0.004, start=20):
    """A lamp that fades from day 20: 0.4% of its light a day. Scores of good jars drift with it"""
    light = np.where(np.arange(days) < start, 1.0, 1 - fall * (np.arange(days) - start))
    alarms = np.array([(rng.normal(9 * (1 - l), 1, 40_000) > best).mean() for l in light])
    sample = light + rng.normal(0, 0.002, days)                  # a white card, photographed daily
    return light, alarms, sample

light, alarms, sample = lamp()
by_card = int(np.argmax(sample < 0.99)); by_waste = int(np.argmax(alarms > 2 * alarms[:20].mean()))
print(f"the white card notices on day {by_card}, the thrown away jars double on day {by_waste}")
print(f"on day 59: {alarms[-1] * DAY:,.0f} good jars thrown away a day, "
      f"instead of {alarms[:20].mean() * DAY:,.0f}")
