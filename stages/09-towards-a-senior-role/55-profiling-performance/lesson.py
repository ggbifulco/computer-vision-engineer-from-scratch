"""Profiling: where time and memory go, on CPU and GPU

Before optimising you measure. You build a profiler, find out why the same sum can be ten times slower, what really holds a GPU back and how to measure without being fooled.
https://futureintelligence.space/academy/paths/computer-vision-engineer/profiling-performance
"""
import sys
import threading
import time
from collections import Counter

import numpy as np

rng = np.random.default_rng(0)
CUSTOMERS = [f"c{i:05}" for i in range(6000)]
ORDERS = [(CUSTOMERS[i], float(p))
          for i, p in zip(rng.integers(0, 6000, 12_000), rng.gamma(2, 20, 12_000))]
BLOCKED = CUSTOMERS[::2]                                         # a list of 3,000 names

def clean(orders):
    return [(who, price) for who, price in orders if who not in BLOCKED]

def features(orders):
    table = {}
    for who, price in orders:
        table.setdefault(who, []).append(price)
    return np.array([(np.mean(v), np.max(v), len(v)) for v in table.values()])

def predict(x, rounds=600):
    w = np.ones((3, 3)) / 3
    for _ in range(rounds): x = np.tanh(x @ w)
    return x

def report(): return predict(features(clean(ORDERS)))

def sample(work, every=0.002, times=5):
    """Looks at the program every 2 thousandths of a second and notes which function is running"""
    seen, me, stop = Counter(), threading.get_ident(), threading.Event()
    ours = {"clean", "features", "predict"}
    def spy():
        last = time.perf_counter()
        while not stop.wait(every):
            f, now = sys._current_frames()[me], time.perf_counter()
            while f and f.f_code.co_name not in ours: f = f.f_back   # who called whom
            if f: seen[f.f_code.co_name] += now - last               # time since the last look
            last = now
    t = threading.Thread(target=spy); t.start()
    begin = time.perf_counter()
    for _ in range(times): work()
    took = (time.perf_counter() - begin) / times
    stop.set(); t.join()
    return took, {k: v / seen.total() for k, v in seen.most_common()}

report()                                                         # the first run is always slower
took, shares = sample(report)
print(f"{took:.2f} seconds", {k: f"{v:.0%}" for k, v in shares.items()})

def at_most(share): return 1 / (1 - share)                       # if that part became free

for name, v in shares.items():
    print(f"{name:9} if it took no time at all: {at_most(v):4.1f} times faster")

BLOCKED = set(BLOCKED)                                           # the only change
faster, after = sample(report)
print(f"\n{faster:.2f} seconds, {took / faster:.1f} times faster",
      {k: f"{v:.0%}" for k, v in after.items()})

def best(f, tries=7):
    """The fastest of some attempts: the others were disturbed by something else"""
    out = []
    for _ in range(tries):
        t = time.perf_counter(); f(); out.append(time.perf_counter() - t)
    return min(out)

a = rng.random((6000, 6000), dtype=np.float32)                   # 36 million numbers, 144 MB
def rows():
    for i in range(0, 6000, 4): a[i].sum()                       # neighbours in memory
def columns():
    for i in range(0, 6000, 4): a[:, i].sum()                    # one every 24 thousand bytes
r, c = best(rows, 3), best(columns, 3)
print(f"same sums, by columns: {c / r:.0f} times slower")

def rate(kb, total=2**24):
    """Billions of numbers per second when the table takes kb kilobytes"""
    x = np.ones(kb * 256, np.float32); y = np.empty_like(x)
    n = max(1, total // len(x))
    def work():
        for _ in range(n): np.add(x, 1, out=y)
    return n * len(x) / best(work, 5) / 1e9

speed = {kb: rate(kb) for kb in (64, 256, 1024, 4096, 16384, 65536)}
for kb, v in speed.items():
    print(f"table of {kb:6} KB: {v:4.1f} billion sums per second")

import tracemalloc

def peak(f):
    """The most memory in use at the same time, in MB"""
    tracemalloc.start(); f(); top = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    return top / 1e6

photos = rng.integers(0, 256, (400, 128, 128, 3), np.uint8)      # 400 small photos, 20 MB
def everything(): return ((photos / 255.0 - 0.5) / 0.25).mean()
def light():
    x = photos.astype(np.float32); x /= 255; x -= 0.5; x /= 0.25
    return x.mean()
def in_pieces():
    means = []
    for i in range(0, 400, 40):
        means.append(((photos[i:i + 40].astype(np.float32) / 255 - 0.5) / 0.25).mean())
    return np.mean(means)

for f in (everything, light, in_pieces):
    print(f"{f.__name__:10} {peak(f):4.0f} MB   result {f():.4f}")

GPU = {"calculations": 60e12, "bytes": 2.0e12}                   # per second: a plausible card

def limit(calculations, moved):
    """Seconds needed, and what is holding us back"""
    think, carry = calculations / GPU["calculations"], moved / GPU["bytes"]
    slow, fast = max(think, carry), min(think, carry)
    return slow, "calculations" if think > carry else "memory", fast / slow

n = 4096
cases = {"adding two tables": (n * n, 3 * 4 * n * n),
         "table times table": (2 * n**3, 3 * 4 * n * n)}
weights = 8e9                                                    # a model with 8 billion weights
for people in (1, 8, 64):                                       # 2 bytes per weight, read once
    cases[f"a word for {people} people"] = (2 * weights * people, 2 * weights)
for name, (k, b) in cases.items():
    s, why, other = limit(k, b)
    print(f"{name:22} {s * 1000:6.2f} ms, limit: {why}, the other part works {other:.0%}")

from concurrent.futures import ThreadPoolExecutor

class Card:
    """A pretend GPU: it accepts the work at once and does it later, one job after the other"""
    def __init__(self): self.line, self.jobs = ThreadPoolExecutor(1), []
    def run(self, seconds): self.jobs.append(self.line.submit(time.sleep, seconds))
    def synchronize(self): [j.result() for j in self.jobs]

card = Card()
def timed(name, *actions):
    t = time.perf_counter()
    for act in actions: act()
    print(f"{name:32} {time.perf_counter() - t:.2f} s")

model = lambda: card.run(0.2)
timed("the model, without waiting:", model)
timed("saving the result, it seems:", card.synchronize)
timed("the model, waiting for the card:", model, card.synchronize)

def training(steps, load, compute, helpers=0, buffer=4):
    """Seconds for the whole training. Helpers prepare the next batches while the card works"""
    card, ready, free = 0.0, [], [0.0] * max(helpers, 1)         # times at which things are done
    for i in range(steps):
        if helpers:
            w = int(np.argmin(free))
            begin = max(free[w], ready[i - buffer] if i >= buffer else 0)
            free[w] = begin + load
            ready.append(free[w]); start = max(card, free[w])
        else: start = card + load
        card = start + compute
    return card, steps * compute / card

for helpers in (0, 1, 2, 4, 8):
    total, used = training(500, 0.30, 0.10, helpers, buffer=2 * max(helpers, 1))
    print(f"{helpers} helpers: {total:4.0f} s, card busy {used:4.0%}")
