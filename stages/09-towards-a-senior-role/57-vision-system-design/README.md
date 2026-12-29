[Computer Vision Engineer from scratch](../../../README.md) / [Towards a senior role](../README.md)

# Designing a computer vision system, from the lens to the interview

The model is a quarter of the work. You design the quality control of a line making ten jars a second: optics, timing, a threshold in euros, evidence, bandwidth, ageing lights. Then two interview cases.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 180 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/57-vision-system-design/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-system-design)

## Why you need it

A jam factory calls you. *"Every now and then a jar with cracked glass gets out. We want a camera with AI that stops them."*

The temptation is to ask for some photos and train a model. Three months later the model is excellent, with 99% on the test set. They install it, and it does not work. The photos are blurred. The answer arrives when the jar is already in the box. Eight per cent of the good jars end up in the bin, and the line manager pulls the plug.

None of these problems concerns the model. They could all have been discovered **beforehand**, with pen, paper and half an hour of sums.

This lesson is that half hour. It is also what gets asked in interviews for senior roles: not *"which network would you use?"*, but *"design the system"*, and the other person watches the order in which you reason. The factory's prices and volumes are made up, but plausible; the method is the real one.

## How it works

### Seven questions, in this order

1. **Which decision does the system take, and what does it cost to get it wrong?** Throwing away a good jar and selling a cracked one do not cost the same.
2. **Can the defect be seen?** If it is not in the photo, no network will find it. Pixels, light, exposure time.
3. **How much time is there?** Physics decides, not you.
4. **Where does it run?** On the spot, on a server in the factory, in the cloud.
5. **Where does the data come from, and how much do you need to believe it?**
6. **What happens when it breaks?** Or when the model is not sure.
7. **How do you notice that it is getting worse?**

The model is not on the list. It comes later, when the answers have already narrowed the choice a lot.

### The belt decides the time

![Camera and ejector](figures/line.en.svg)

The jar passes under the camera and 30 centimetres later arrives in front of the ejector, a puff of air that pushes it away. At 1.5 metres a second it takes 200 milliseconds. It is the **latency budget**, the total time to share between photo, transfer, network and command.

### The defect decides the pixels

If the smallest defect is $d$ wide and you want at least $k$ pixels on it, each pixel covers $d / k$ millimetres. On a scene $L$ wide you need

$$N = \frac{L \cdot k}{d}$$

pixels. In words: how many defects fit in a row, times how many pixels you want on each. And while the shutter is open the jar moves: to avoid blur, in that time it must cover less than one pixel.

![Exposure time and movement](figures/exposure.en.svg)

With such a short exposure very little light gets in. This is why a real line has powerful flashes, synchronised with the camera: **the lighting is part of the model**.

## Build it

### Step 1: which camera

Three possible defects, on a jar 120 mm wide running at 1.5 metres a second.

```python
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
```
```text
a dent, 2 mm           240 pixels across, exposure under 333 microseconds
a scratch, 0.4 mm     1200 pixels across, exposure under 67 microseconds
a crack, 0.1 mm       4800 pixels across, exposure under 17 microseconds
```

For the dent a webcam is almost enough. For the scratch you need an industrial camera of a couple of megapixels. For the 0.1 mm crack you go to 4,800 pixels and 17 microseconds: another expense. So the first question to ask the client is *"what is the smallest defect that **must** be stopped?"*, and the answer must be written down. We agree on 0.4 mm.

### Step 2: on the spot or in the cloud?

Ten jars a second, 16 hours a day: 576,000 jars. We compare a small computer beside the belt with a server in the cloud, much more powerful.

```python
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
```
```text
on the line: half within 37 ms, 99.9% within 45, late jars a day: 0
in the cloud: half within 82 ms, 99.9% within 277, late jars a day: 5,645
```

![The times compared](figures/deadline.en.svg)

The cloud has an average of 82 milliseconds, well under 200. And yet 5,645 jars a day go by before the answer: more than all the bad ones put together. **When there is a physical deadline, the average does not matter: the tail does.** And the network, sooner or later, goes down. The decision is made: we compute on the spot.

### Step 3: the threshold, in euros

A good jar thrown away costs 60 cents. A cracked one sold, between complaint and reputation, 90 euros. One in 2,000 is bad. The model gives each jar a score; from what value up do we throw it away?

```python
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
```
```text
catching 99%: caught 99.0%, good thrown 46,506, bad sold 3, 28,163 euros a day
the cheapest: caught 89.4%, good thrown 2,004, bad sold 31, 3,952 euros a day
```

![The cost as the threshold changes](figures/threshold.en.svg)

"It catches 99% of the bad ones" sounds great, and costs 28,163 euros a day, because it throws away 46,506 good jars. The cheapest threshold catches 89% of them and costs 3,952. When defects are rare, almost all the alarms are false, even with an excellent model.

A caution: if a crack can **hurt** someone, 90 euros is the wrong number, and the threshold is not chosen in euros alone. Ask.

### Step 4: looking twice

An idea worth more than a better model: the first threshold only picks the **suspects**, and a second photo, with a different light, decides.

```python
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
```
```text
one look: 3,952 euros a day; two looks: 2,142
second look at 13,078 jars a day (2%), thrown away 1,141, bad sold 16
```

![The suspects and the second photo](figures/funnel.en.svg)

The cost almost halves, from 3,952 to 2,142 euros a day, and half as many cracked jars get sold. The second photo is taken of 2% of the jars, so it can be slower and more accurate. It works because the second light shows **different** things: retaking the same photo would be almost useless.

### Step 5: how much evidence to believe it

Before switching on, the client asks: *"how many bad ones get past you?"*

```python
def proof(misses, n, z=1.96):
    """The worst miss rate still compatible with what we saw (Wilson interval)"""
    p = misses / n; m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (p + z * z / (2 * n) + m) / (1 + z * z / n)

for n, misses in ((30, 0), (100, 1), (400, 4), (2000, 20)):
    print(f"{misses:2} missed out of {n:4} bad jars: the true rate could be {proof(misses, n):.1%}")
print(f"bad jars in a day: {DAY / 2000:.0f}; of the rarest kind, 1 in 100: {DAY / 2000 / 100:.1f}")
```
```text
 0 missed out of   30 bad jars: the true rate could be 11.4%
 1 missed out of  100 bad jars: the true rate could be 5.4%
 4 missed out of  400 bad jars: the true rate could be 2.5%
20 missed out of 2000 bad jars: the true rate could be 1.5%
bad jars in a day: 288; of the rarest kind, 1 in 100: 2.9
```

Thirty out of thirty looks perfect, but is compatible with a system that misses one in nine. To promise something under 2% you need about two thousand bad jars.

How long does it take to collect them? 288 a day: a week. But the rarest defect, one in a hundred, happens **three times a day**: to have a few hundred takes months. It is the item that stretches almost every project, and must be said at the first meeting. It gets shorter by breaking jars on purpose, with a model that only learns what a good jar is like, or with synthetic images, as long as the final test stays **real**.

### Step 6: images are heavy

Four cameras per line, 5 megabytes a photo.

```python
def plant(lines, cameras=4, fps=10, megabytes=5.0, store=0.01, days=90):
    """Moving and keeping images. store: share of the images worth keeping"""
    flow = lines * cameras * fps * megabytes                     # megabytes per second
    day_tb = flow * 16 * 3600 / 1e6
    return flow * 8 / 1000, day_tb, day_tb * store * days

for n in (1, 8):
    gbit, tb, kept = plant(n)
    print(f"{n} lines: {gbit:.1f} gigabit a second, {tb:.0f} TB a day; 1% for 90 days: {kept:.0f}")
```
```text
1 lines: 1.6 gigabit a second, 12 TB a day; 1% for 90 days: 10
8 lines: 12.8 gigabit a second, 92 TB a day; 1% for 90 days: 83
```

Eight lines produce 92 terabytes a day. Sending them out of the factory is impossible, keeping them all is useless. You keep 1%, but a **chosen** 1%: all the rejects, the cases close to the threshold, and a random sample. Without the random sample you would never discover the defects the model does not even suspect.

### Step 7: light ages

From the twentieth day the lamp loses 0.4% of its light a day. The eye does not notice. A white card, photographed every morning, does.

```python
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
```
```text
the white card notices on day 24, the thrown away jars double on day 27
on day 59: 56,995 good jars thrown away a day, instead of 1,965
```

![The lamp and the thrown away jars](figures/lamp.en.svg)

The card raises the alarm on day 24, before the thrown away jars double, and above all it says **why**. If nobody looks, after 59 days 56,995 good jars a day are thrown away. Nobody touched the model: the world in front of it changed.

Run it: `python learn.py run 57`.

## In production

### The document to hand over

Two pages, not thirty.

| Item | For the factory |
|---|---|
| Decision | Eject the jar, or not |
| Smallest defect | 0.4 mm, signed by the client |
| Optics | 1,200 pixels across, exposure under 67 µs, synchronised flash |
| Time | 200 ms available, 45 used in 99.9% of cases |
| Where | One computer per line, one server in the factory for data and training |
| Threshold | Two stages, about 2,100 euros a day estimated |
| If it breaks | The belt slows down and a person checks |
| Evidence | 2,000 real bad jars, then a month in the shadow |
| Alarms | White card, percentage of rejects, response time |

"In the shadow" (*shadow mode*) means that the system looks and writes down what it would do, without ejecting anything. You compare it with the people, and only then connect the ejector.

### If it breaks

Decide for each failure whether the system **opens** (lets everything through) or **closes** (stops everything). For jam, perhaps you let it through and raise a warning. For a medicine, you stop. It is not a technical choice: have it written by whoever answers for the product.

### Case 1: the queues in 300 shops

*"We want to know when to open another till."* Eight cameras per shop, 2,400 in all.

- **Decision**: opening a till. A mistake costs little, a delay of 20 seconds is fine.
- **Bandwidth**: 2,400 videos of 2 megabits are 4.8 gigabits a second, day and night. Better a small computer in each shop, sending only **numbers**.
- **Computing**: 5 images a second for 8 cameras make 40 a second per shop. An edge device is enough.
- **Privacy**: they are people. No faces, no recognition, the videos do not leave and are not kept. It must be decided beforehand, with whoever is in charge of it.
- **The real problem**: 300 different views. You need to set up each camera in ten minutes, update 300 computers remotely and know which ones are off.

### Case 2: pylons seen from a drone

*"We photograph 20,000 pylons a year, 60 photos each. Find the broken parts."*

- **Decision**: sending a team. Missing a fault is serious, a false alarm costs a glance at a photo.
- **Time**: days. Here the cloud is perfect, at night and with cheaper machines.
- **Size**: 1.2 million photos of 45 megapixels. A broken insulator is a few pixels, so you do not shrink: you cut each photo into about 130 tiles. That is 156 million tiles; at 1,000 a second, about 43 hours of one card.
- **People**: the model **sorts** the photos, from the most suspicious. Whoever inspects starts from the top.
- **Data**: very few real faults. You start from healthy parts and look for the anomaly.

Same discipline, opposite choices. If in an interview you propose the same architecture for both, the other person has already understood.

### How long a project like this takes

An honest estimate, to give the order of magnitude: two weeks of tests with lights and lenses, one or two months of data collection, a few weeks of model, a month in the shadow. The model is the shortest part. Say so at once: almost everybody expects the opposite.

### In the interview

1. First five minutes: questions. What happens after the decision? How rare is the defect? Who looks today?
2. Do the sums out loud, rounding.
3. Draw the path of an image, from the lens to the action.
4. Choose one difficult thing and go deep.
5. Close with what you do **not** know and how you would find out.

## Where it breaks

- **The sample brought to the office.** Photographed with a phone, unhurried, it is another world. Tests are done on the line, in motion.
- **A defect defined by word of mouth.** Two expert people, the same 200 jars: if they agree only 85% of the time, the model cannot do better. Measure it first.
- **Train and test from the same shift.** Consecutive photos are almost identical. Split by day and by line.
- **The new product.** In March the red label arrives, and the model throws everything away. Ask for the product calendar.
- **The ejector that hits the one beside.** The decision is right, the jar is wrong. Each photo must have the number of its jar, read from the belt's encoder.
- **No button to switch it off.** Whoever works on the line must be able to exclude the system in a second. If they cannot, they will find another way.

## Key terms

| Term | What it means |
|---|---|
| Latency budget | The total time, to share between the parts |
| Exposure | How long light gets in |
| Motion blur | The blur of what moves |
| False reject | A good piece thrown away |
| Two stages | A fast filter, then an accurate check on the suspects |
| Shadow mode | The system looks but does not act |
| Edge | Computing done beside the camera |
| Fail-open, fail-closed | In case of failure: let through or stop |
| Encoder | The sensor that says how far the belt has moved |
| Tiling | Cutting a large image into squares |
| Wilson interval | How different the true value can be from the measured one |

## Exercise: Half an hour of sums before the model

Write the sums that decide whether a computer vision system can work.

- **`camera`** computes the pixels and the longest exposure. *Hint: a pixel covers `defect / pixels_on_defect` millimetres; during the exposure the object must not move by more than one pixel.*
- **`late_share`** says how many pieces go by before the answer. *Hint: the time available is distance divided by speed.*
- **`cheapest`** chooses the threshold in euros. *Hint: try every score as a threshold, plus one that throws nothing away.*
- **`evidence`** says how many bad pieces you need, without mistakes, to promise a certain percentage. *Hint: look for the smallest `n` with `(1 - rate) ** n <= 1 - confidence`.*
- **`tiles`** counts the squares to cut a large photo into, with some overlap.
- **`keep`** chooses which images to store: all the rejects, the uncertain cases and a random sample.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 57
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Change a number.** The client doubles the speed of the belt. Which rows of the document change? *Hint: redo steps 1, 2 and 6, and look at which limit breaks first.*
2. **Rarer defects.** Bring `bad_share` to 1 in 20,000. Where does the cheapest threshold end up? *Hint: at a certain point it pays to do nothing. Find that point.*
3. **A case of yours.** Choose between a car park that reads number plates, an app that recognises mushrooms, a machine that sorts waste. Write the two pages, with all the sums. *Hint: for mushrooms, start from the cost of a mistake. Perhaps the right product is another one.*
4. **Simulate the interview.** Forty-five minutes, out loud, with someone who interrupts you. *Hint: record yourself, and count how many minutes go by before you name a network. Fewer than ten is too few.*

**Done when** you can say how many pixels, how many milliseconds, how many euros and how much evidence you need before talking about models, and the two pages stand up to the questions of someone who disagrees.

## Check your understanding

**1. You must see a scratch of 0.4 mm on a jar 120 mm wide, with at least 4 pixels on the defect. How many pixels do you need across?**

- **A.** About 300
- **B.** About 1,200
- **C.** About 12,000

<details>
<summary>Answer</summary>

**B.** 0.4 mm divided by 4 makes 0.1 mm per pixel. 120 divided by 0.1 makes 1,200.

</details>

**2. You send the photos to the cloud. On average the answer arrives in 82 milliseconds, and you have 200. Is it fine?**

- **A.** Yes, it is less than half
- **B.** No: the slow cases matter, and every day thousands of jars go by before the answer
- **C.** Yes, if the network is paid for

<details>
<summary>Answer</summary>

**B.** With 576,000 jars a day, even 1% of slow answers is 5,645 unchecked jars.

</details>

**3. The model catches 99% of the bad jars, but throws away 8% of the good ones. One bad jar in 2,000. What do you propose?**

- **A.** It is fine, 99% is high
- **B.** Work out what each kind of error costs and choose the cheapest threshold
- **C.** Remove the model

<details>
<summary>Answer</summary>

**B.** That 99% costs 28,163 euros a day. The cheapest threshold costs 3,952.

</details>

**4. You tested the system on 30 bad jars and it caught them all. What can you say?**

- **A.** That it is never wrong
- **B.** That it misses at most 1%
- **C.** That it could still miss 11%: more evidence is needed

<details>
<summary>Answer</summary>

**C.** Thirty out of thirty is compatible with a system that misses one in nine.

</details>

**5. Good jars thrown away have been rising slowly for two weeks, and nobody has touched the model. Where do you look first?**

- **A.** The light and the lens
- **B.** The number of epochs
- **C.** The Python version

<details>
<summary>Answer</summary>

**A.** A lamp that loses 0.4% a day brings the thrown away jars from 1,965 to 56,995 a day in less than six weeks.

</details>

## Go deeper

- [Rules of machine learning (Google)](https://developers.google.com/machine-learning/guides/rules-of-ml)
- [GenICam: the standard for industrial cameras](https://www.emva.org/standards-technology/genicam/)
- [NVIDIA DeepStream developer guide](https://docs.nvidia.com/metropolis/deepstream/dev-guide/)

---

[← 56. Reliability: measurable promises, load and incidents](../56-reliability-slo/README.md) &nbsp;·&nbsp; [58. Leading a technical project: deciding, writing, helping others grow →](../58-technical-leadership/README.md)
