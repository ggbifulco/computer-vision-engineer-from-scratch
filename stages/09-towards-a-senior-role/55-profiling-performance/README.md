[Computer Vision Engineer from scratch](../../../README.md) / [Towards a senior role](../README.md)

# Profiling: where time and memory go, on CPU and GPU

Before optimising you measure. You build a profiler, find out why the same sum can be ten times slower, what really holds a GPU back and how to measure without being fooled.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 160 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/55-profiling-performance/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/profiling-performance)

## Why you need it

A report that usually takes half a second begins to slow down. Three people suggest three solutions: rewrite the model in C++, buy a GPU, move to a larger cloud. They cost respectively a month, two thousand euros and a bill forever.

Someone else instead spends five minutes **measuring**. They find that 80% of the time goes into one line that looks for a name inside a list. They change it, and the report becomes five times faster. Cost: one word.

We all have an intuition about what is slow, and it is usually wrong. **Profiling** is the method for knowing: you look at the program while it runs and write down where it spends its time, or how much memory it uses.

With GPUs it matters even more, because they are expensive and because they fool you. A card can look busy and do very little, and the clock can tell you zero while it is still working. In this lesson you build the tools in miniature, so that afterwards you can read the real ones.

## How it works

### How much can you gain, at most?

If a part takes the share $p$ of the time and you make it vanish completely, the rest remains. The largest possible gain is

$$\text{times faster} = \frac{1}{1 - p}$$

It is called **Amdahl's law**. With $p = 0.5$ the maximum is 2. With $p = 0.1$ it is 1.11, even if you work on it for a month.

![Amdahl's law](figures/amdahl.en.svg)

*The two dots are the functions of the program we will measure. Which one is worth working on?*

Hence the cycle of those who optimise: **measure, change the largest part, measure again**. After each change the ranking is different.

### Two ways of spying on a program

- A **sampling** profiler looks every few milliseconds at which function is running. It is light and you can use it on a service in production too, but very short functions escape it.
- A **deterministic** profiler notes every call, with its start and end. It is complete, but it slows the program down, especially if it has many small functions.

### Memory is a ladder

The processor computes in fractions of a billionth of a second. The numbers, though, are far away.

![The ladder of memories](figures/ladder.en.svg)

*Orders of magnitude, different from one computer to another. A nanosecond is a billionth of a second.*

Between the processor and the **RAM** there are small, fast memories, the **caches**, which keep recently used data close at hand. RAM does not deliver one number at a time: it delivers blocks of 64 bytes, that is, 16 numbers of 4 bytes. If you need the neighbour too, you already have it.

![By rows and by columns](figures/layout.en.svg)

*A table is a line of numbers, one row after another. Reading it by columns means jumping.*

### What holds a GPU back

A GPU does two things: it moves numbers from its memory to its calculators, and it calculates. It does them together, so the slower one decides the time:

$$t = \max\left(\frac{\text{calculations}}{\text{calculations per second}},\ \frac{\text{bytes moved}}{\text{bytes per second}}\right)$$

So what counts is the ratio between calculations and bytes: it is the **intensity** of the work.

![The roofline model](figures/roofline.en.svg)

*It is called a roofline. On the left memory is in charge, on the right the calculations are.*

Adding two tables needs one calculation every 12 bytes: the card spends its time moving numbers. Multiplying two large tables uses each number again thousands of times, and reaches the roof. An LLM writing a word for a single person is in between, in the area limited by memory.

### What CUDA is

**CUDA** is the system used to program NVIDIA GPUs. A program for the GPU is called a **kernel**: it describes what to do for a single element, and the card runs it for thousands of elements together, in groups of 32 that move in step. This is why GPUs love identical work on lots of data and suffer when each element takes a different road.

You usually do not write kernels: PyTorch already has thousands. But knowing they exist explains many things, for example why many small operations are slower than a large one: each launch has a fixed cost.

## Build it

The times in this lesson are really measured, so on your computer they will be different. What matters is the ratios.

### Step 1: building a profiler

`report` cleans 12,000 orders, computes a few numbers per customer and applies a pretend model. `sample` starts a second thread of execution that every 2 milliseconds looks at which function is active, and gives it the time that has passed since the last look.

```python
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
```
```text
0.37 seconds {'clean': '79%', 'predict': '14%', 'features': '7%'}
```

The model, which everyone suspected, takes just over 10%. The real culprit is `clean`: for each order it goes through a list of 3,000 names to see whether the customer is blocked. That makes about 18 million comparisons.

### Step 2: changing one word

First let us ask how much there is to gain. Then we turn the list into a `set`, which finds a name without going through them all.

```python
def at_most(share): return 1 / (1 - share)                       # if that part became free

for name, v in shares.items():
    print(f"{name:9} if it took no time at all: {at_most(v):4.1f} times faster")

BLOCKED = set(BLOCKED)                                           # the only change
faster, after = sample(report)
print(f"\n{faster:.2f} seconds, {took / faster:.1f} times faster",
      {k: f"{v:.0%}" for k, v in after.items()})
```
```text
clean     if it took no time at all:  4.7 times faster
predict   if it took no time at all:  1.2 times faster
features  if it took no time at all:  1.1 times faster

0.07 seconds, 5.0 times faster {'predict': '66%', 'features': '34%'}
```

The gain is close to the maximum Amdahl allows for `clean`, which has now vanished from the ranking. If we wanted to go on, it would now be the turn of `predict`. But is it worth it? The report takes about a tenth of a second: we would probably stop here. **Deciding when to stop is part of the job.**

### Step 3: the same numbers, ten times slower

A table of 36 million numbers. We sum one row in four, then one column in four: the number of sums is identical. Then we measure how many numbers per second the processor handles when the table is small and when it is large.

```python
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
```
```text
same sums, by columns: 9 times slower
table of     64 KB:  5.6 billion sums per second
table of    256 KB:  8.2 billion sums per second
table of   1024 KB:  5.8 billion sums per second
table of   4096 KB:  5.3 billion sums per second
table of  16384 KB:  1.9 billion sums per second
table of  65536 KB:  2.0 billion sums per second
```

By columns it takes about ten times as long, only because of the order in which you read. And the second part shows the ladder: as long as the table fits in the caches the processor runs, when it must go to RAM it slows down three or four times.

The practical rule: keep close together the data you use together, and work in pieces small enough to fit in the cache.

### Step 4: peak memory

We prepare 400 small photos for a network: divide by 255, take away the mean, divide by the deviation. Three versions of the same calculation. `peak` measures the most memory used at the same moment.

```python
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
```
```text
everything  315 MB   result -0.0003
light        79 MB   result -0.0003
in_pieces    16 MB   result -0.0003
```

The photos take 20 MB. The first version reaches 315, for two reasons: `/ 255.0` creates 8-byte numbers in place of 1, and each operation builds a new table while the old one is still in memory. The second uses 4-byte numbers and always changes the same table. The third works on 40 photos at a time. The result does not change.

On a GPU it is the same story, with the message `out of memory` on top: what counts is the **peak**, not the average.

### Step 5: calculation or memory?

No GPU: we use the formula. We take a plausible card, which does 60,000 billion calculations per second and moves 2,000 billion bytes.

```python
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
```
```text
adding two tables        0.10 ms, limit: memory, the other part works 0%
table times table        2.29 ms, limit: calculations, the other part works 4%
a word for 1 people      8.00 ms, limit: memory, the other part works 3%
a word for 8 people      8.00 ms, limit: memory, the other part works 27%
a word for 64 people    17.07 ms, limit: calculations, the other part works 47%
```

The last three lines explain how LLMs are served. To write a word you must read all 8 billion weights: 16 GB, 8 milliseconds. If the word is for a single person, the calculators work 3% of the time. If there are 8 people, the read is the same and **the time does not change**: seven answers for free. At 64 the calculations are in charge, and the time begins to rise.

It also explains why quantisation speeds things up: with 1-byte weights instead of 2 there is half as much to read. The calculation is simplified, because it ignores the memory of the conversation, but the order of magnitude is right.

### Step 6: the clock that lies

When Python asks the GPU for something, it puts the order in a queue and goes on at once. `Card` imitates this behaviour: it accepts the work instantly and does it later.

```python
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
```
```text
the model, without waiting:      0.00 s
saving the result, it seems:     0.20 s
the model, waiting for the card: 0.20 s
```

![What the clock really measures](figures/queue.en.svg)

*The wait falls on the first line that needs the result.*

Without waiting, the model looks free and saving looks very slow. If you trust that, you spend a week optimising the saving. The right line is the third: before stopping the clock you call `synchronize`.

### Step 7: the card that waits for data

Each training step needs a batch of images, which the CPU reads and prepares in 0.3 seconds. The GPU then takes 0.1 seconds. We try with more processes preparing in advance.

```python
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
```
```text
0 helpers:  200 s, card busy  25%
1 helpers:  150 s, card busy  33%
2 helpers:   75 s, card busy  66%
4 helpers:   50 s, card busy  99%
8 helpers:   50 s, card busy  99%
```

![How busy the GPU is](figures/loader.en.svg)

*From 4 processes on, the data is no longer the limit.*

Without help the card works a quarter of the time, and you are paying for the rest for nothing. In theory 3 processes are enough, 4 to be safe: from there on adding more is useless, because now the GPU is in charge. Four times faster, without touching the model.

Run it: `python learn.py run 55`.

## In production

### The real tools

| Question | Tool |
|---|---|
| Which Python function is slow? | `py-spy top --pid 1234`, also on a process already running |
| What calls what, and how many times? | `python -m cProfile -s cumtime app.py` |
| Who is using memory? | `tracemalloc`, or `memray` |
| What is the GPU doing, operation by operation? | `torch.profiler` |
| And further down? | NVIDIA Nsight Systems |
| Is the GPU busy? | `nvidia-smi dmon`, to be read with caution |

A **flame graph** draws the samples of a profiler: each rectangle is a function, those above are called by those below, and the width is the time. You look for wide rectangles. With py-spy you get one like this: `py-spy record -o profile.svg --pid 1234`.

### A profile with PyTorch

```python
import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             schedule=schedule(wait=1, warmup=2, active=3),       # skip the first steps: they are unusual
             on_trace_ready=lambda p: p.export_chrome_trace("trace.json"),
             profile_memory=True) as prof:
    for step in range(6):
        with record_function("load the batch"):
            x, y = next(batches)
        with record_function("forward and backward"):
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
        opt.step(); opt.zero_grad()
        prof.step()                                               # tells the profiler that a step is over

print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))
```

The `trace.json` file opens on `ui.perfetto.dev` and shows a timeline, one row for the CPU and one for the GPU. **The empty spaces in the GPU row are your work to do.**

### How to read the timeline

| What you see | Likely cause | What to try |
|---|---|---|
| A gap at the start of each step | The data arrives late | `num_workers`, `pin_memory=True`, images already resized |
| Many tiny blocks far apart | Too many small launches | `torch.compile`, larger batches, fewer Python loops |
| Regular pauses halfway through a step | `.item()`, `print(loss)` or `.cpu()` forcing a wait | Read the loss every 100 steps |
| Solid blocks, but slow | Limited by memory or calculation | `bfloat16` precision, optimised attention, quantisation |

### `nvidia-smi` says 100%

That number is the percentage of time in which **at least one** kernel was running. Even a tiny job takes it to 100%. Look at the power drawn instead: a 700 watt card using 250 is waiting for something.

### When to write C++ or CUDA

In this order, and stop as soon as it is enough:

1. a better algorithm, as in step 2;
2. NumPy or PyTorch operations in place of loops;
3. `torch.compile` or Numba, which compile your Python code;
4. a library that already does it;
5. only at the end, a piece written by hand in C++ or CUDA, which someone will have to maintain.

### Measuring well

- **Warm up before measuring.** The first runs load libraries, fill the caches and compile.
- **Repeat and take the minimum or the median**, not the average: an antivirus waking up ruins it.
- **Change one thing at a time**, and write down how it was before.
- **Use real data.** A 20-word text says nothing about a 20,000-word one.
- **Keep a speed test** in the CI, with a wide threshold. Otherwise in six months someone will put the list back.

## Where it breaks

- **Optimising by intuition.** It is the most common way of making unreadable some code that was not slow.
- **Measuring a piece and forgetting the journey.** The model answers in 20 milliseconds, the page in 3 seconds: the other 2.98 were somewhere else.
- **Leaving `print(loss)` at every step.** It forces the CPU to wait for the GPU each time. It looks harmless and can cost a quarter of the speed.
- **Raising `num_workers` at random.** Each process takes memory. Beyond the number of cores training slows down, and sometimes the computer freezes.
- **Emptying the GPU cache at every step.** `torch.cuda.empty_cache()` does not free the memory you are using, and forces it to be requested again. If memory is short, look for who is holding it.
- **Comparing times taken on different machines.** Even two equal machines in the cloud can give different numbers. Measure before and after on the same one, at the same time of day.
- **Gaining 5% and losing clarity.** Code is read many more times than it is optimised.

## Key terms

| Term | What it means |
|---|---|
| Profiling | Measuring where a program spends time and memory |
| Sampling profiler | It looks every now and then at what is running |
| Amdahl's law | The largest gain depends on how much the part you improve weighs |
| Cache | A small, fast memory close to the processor |
| Peak memory | The most used at the same moment |
| CUDA | The system for programming NVIDIA GPUs |
| Kernel | A program the GPU runs on thousands of elements together |
| Memory bandwidth | How many bytes per second can be moved |
| Roofline | The chart that says whether the limit is memory or calculation |
| Asynchronous | The order leaves at once, the work ends later |
| Flame graph | A drawing of the samples: the wider, the more time it takes |

## Exercise: Reading a profile and finding the limit

Write the tools for understanding where time goes, on CPU and on GPU.

- **`speedup`** applies Amdahl's law: a part that weighs `share` becomes `factor` times faster. *Hint: with an infinite `factor` only the rest of the program remains.*
- **`self_time`** reads a list of samples. Each sample is the stack of the active functions, from the outermost to the innermost. Self time goes only to the last. *Hint: it is the number that says where to act.*
- **`total_time`** instead gives the sample to all the functions of the stack. *Hint: if a function calls itself, it appears twice but must be counted only once.*
- **`bottleneck`** says whether a job on a GPU is held back by memory or by calculations, and how long it takes.
- **`free_batch`** finds how many people you can serve together without the time going up. *Hint: the bytes do not change with the people, the calculations do.*
- **`gpu_busy`** measures what share of the time the card was working, given a list of intervals that can overlap. *Hint: sort them by start and join them.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 55
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **The second slowest part.** After step 2, improve `features` without changing its result. *Hint: sort the orders by customer and use `np.add.reduceat` and `np.maximum.reduceat`. How much does Amdahl predict? How much do you get?*
2. **Lighter weights.** In step 5 take the weights to 1 byte and then to half a byte. How many words per second for one person? From how many people on are the calculations in charge? *Hint: change only the bytes moved.*
3. **The peak in your code.** Measure a function of yours with `peak` and halve its memory. *Hint: look for tables in `float64` and those kept alive for no reason.*
4. **A real training.** On Colab, with a free GPU, profile ten steps of a small network and open `trace.json`. *Hint: put a `time.sleep(0.05)` on purpose in the data loading and see where the gap appears.*

**Done when** you have made a real program at least twice as fast, can show the profile before and after, can say what limits it now, and have decided, with a number, that it is not worth going further.

## Check your understanding

**1. A function takes 10% of the total time. You make it a thousand times faster. How much does the program improve?**

- **A.** A thousand times
- **B.** By about 11%
- **C.** By half

<details>
<summary>Answer</summary>

**B.** The remaining 90% takes as long as before: 1 divided by 0.9 is 1.11. It is Amdahl's law, and it is why you measure before choosing.

</details>

**2. You sum a NumPy table by rows and then by columns. The numbers are the same. Why are the times not?**

- **A.** By rows the numbers are neighbours in memory, and they already arrive in blocks
- **B.** There are more columns
- **C.** NumPy has a flaw

<details>
<summary>Answer</summary>

**A.** Memory delivers blocks of 64 bytes. By rows you use them whole, by columns you use a single number and throw away the rest.

</details>

**3. You measure the model on a GPU with time.time() and get almost zero. What happened?**

- **A.** The GPU is extremely fast
- **B.** You measured the time to give the order, not the time to carry it out
- **C.** The clock is imprecise

<details>
<summary>Answer</summary>

**B.** Python puts the work in a queue and goes on. Before reading the clock you must wait for the card, with torch.cuda.synchronize().

</details>

**4. An LLM answers one person at a time and the GPU does very few calculations. What holds it back?**

- **A.** The temperature
- **B.** The number of calculations
- **C.** Reading the weights from memory

<details>
<summary>Answer</summary>

**C.** For each word all the weights are read again. Serving several people together uses the same read, and that is the reason for batching.

</details>

**5. During training the GPU is 25% busy. What is the first suspect?**

- **A.** The data arrives too slowly
- **B.** The network is too deep
- **C.** The learning rate is low

<details>
<summary>Answer</summary>

**A.** If preparing a batch takes three times as long as the computation, the card waits. More parallel processes solve it.

</details>

## Go deeper

- [PyTorch: performance tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- [Making deep learning go brrrr from first principles](https://horace.io/brrr_intro.html)
- [py-spy: sampling profiler for Python](https://github.com/benfred/py-spy)

---

[← 54. Reading a paper and redoing its experiment](../54-reading-papers/README.md) &nbsp;·&nbsp; [56. Reliability: measurable promises, load and incidents →](../56-reliability-slo/README.md)
