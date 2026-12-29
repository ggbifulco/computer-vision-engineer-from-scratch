[Computer Vision Engineer from scratch](../../../README.md) / [Detection, segmentation and tracking](../README.md)

# Data for computer vision: collecting, labelling, checking

Two people look at the same scratch and give different answers. You learn to write clear rules, find wrong labels, choose which photos to label and prepare a test you can trust.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/23-vision-data/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-data)

## Why you need it

A company wants to find the scratches on its parts. Two people, Anna and Luca, receive 300 photos and a simple instruction: "mark the scratches". In the end we compare the answers and they agree only 64% of the time.

Neither of them is careless. For Anna a 5 millimetre mark is a scratch, for Luca it is not. Nobody had said where the border is.

Now think of the model. It will learn from those labels, so it will see the same mark called "scratch" once and "nothing" another time. No architecture can fix that: if the question is confused, so will the answer be.

In a computer vision project choosing the model takes an afternoon. Collecting the data takes months, and decides the result. In this lesson you will see four things worth more than a change of model:

- a well written rule takes that agreement from 64% to 97%;
- 60 of the right photos are worth more than another thousand like those you have;
- almost all the wrong labels are found by looking again at a fifth of the photos;
- a wrong way of splitting the data hands you a 100% that does not exist.

## How it works

### What gets annotated

**Annotating** means writing the right answer on each photo. The type of annotation depends on what you want to obtain.

![Four kinds of annotation for the same photo](figures/kinds.en.svg)

*From left to right the information increases, and so does the work. Photo by vultilion, CC BY 2.0.*

| Annotation | Answers | Work |
|---|---|---|
| **Class** | What is in the photo? | Very little |
| **Bounding box** | Where are the objects, and how many? | A few seconds per object |
| **Mask** | Which pixels belong to the object? | A lot, if done by hand |
| **Points** (*keypoints*) | Where are the parts, for example elbows and knees? | Depends on how many |

The rule is to take **the simplest one that solves the problem**. To count cars boxes are enough. To measure the area of a stain you need the mask.

### Rules first

The written instructions are called **annotation guidelines**. For each class you need a definition with a measurable criterion, right examples, wrong examples and above all the **doubtful cases**, with the decision made: the half-covered scratch, the reflection that looks like a scratch, the car of which only the bumper shows.

![Two people look at the same marks: the rule removes the disagreement](figures/rule.en.svg)

*Each bar is a mark, placed according to its length.*

To know whether the rules work, have the same photos annotated by two people who do not talk to each other and measure the agreement. But the percentage of equal answers is misleading. If scratches are rare, someone who always says "no scratch" will almost always agree with anyone. You need to remove the agreement you would get **by chance**. **Cohen's kappa** does it:

$$\kappa = \frac{p_o - p_c}{1 - p_c}$$

- $p_o$ is the observed agreement, that is the share of equal answers;
- $p_c$ is the agreement you would have if each person answered at random, with their own habits.

It is 1 if agreement is perfect and 0 if it is that of chance. As a guide, above 0.8 is very good, below 0.6 you had better rewrite the rules.

A sum by hand: two people agree on 90 photos out of 100, and by chance they would on 80. Kappa is $(0.90 - 0.80) / (1 - 0.80) = 0.5$. That 90% was less impressive than it looked.

### Covering everything that can happen

Make a list of what changes in production: light, camera, place, season, distance, dirt. Then count how many photos you have for each important combination. The empty boxes are where the model will fail.

![A few photos of the missing condition count more than many of the usual ones](figures/slices.en.svg)

*The total is always 1,200 photos. Only the mix changes.*

The chart also tells you when to stop: going from 300 to 600 night photos hardly helps any more.

### A cycle, not a phase

![Data is not collected once: it is a cycle](figures/loop.en.svg)

*It pays to start with a few hundred photos and go round three times, rather than label ten thousand and discover a mistake in the rules.*

At each round the model helps to choose the next work, in two ways:

- **finding errors:** if a photo is labelled "3" but for the model a 3 is almost impossible, it is worth looking at again;
- **choosing what to label:** the photos on which the model hesitates teach more than those it already recognises. It is called **active learning**.

## Build it

### Step 1: Anna, Luca and kappa

We simulate 300 marks of different lengths and two people, each with their own border and a bit of imprecision in the eye.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsClassifier

rng = np.random.default_rng(0)
length = rng.exponential(4, 300) + 0.5                           # 300 marks on metal, in mm

def person(limit, eye):
    """Says "scratch" above their own limit; `eye` is how badly they judge the length"""
    return length + rng.normal(0, eye, len(length)) > limit

def kappa(a, b):
    """Agreement, once the agreement that chance would give is removed"""
    seen = (a == b).mean()
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (seen - chance) / (1 - chance)

anna, luca = person(4, 1.5), person(9, 1.5)                      # "mark the scratches"
print(f"no rule:   same answer {(anna == luca).mean():.0%}, kappa {kappa(anna, luca):.2f}")
anna, luca = person(6, 0.4), person(6, 0.4)                      # "over 6 mm, use the ruler"
print(f"with rule: same answer {(anna == luca).mean():.0%}, kappa {kappa(anna, luca):.2f}")
lazy = np.zeros(300, bool)                                       # always "no scratch"
rare = length > 13
print(f"rare scratches, lazy person: same answer {(rare == lazy).mean():.0%},",
      f"kappa {abs(kappa(rare, lazy)):.2f}")
```
```text
no rule:   same answer 64%, kappa 0.30
with rule: same answer 97%, kappa 0.94
rare scratches, lazy person: same answer 94%, kappa 0.00
```

With the rule "over 6 mm, measured with the ruler" kappa goes from 0.30 to 0.94. The last line is the warning: with rare scratches, a person who does not even look at the photos agrees 94% of the time. Kappa notices at once.

### Step 2: what a night photo is worth

We use real handwritten digits and pretend some were photographed at night, with little light and noise. The total number of photos stays 1,200: only the mix changes.

```python
X, y = load_digits(return_X_y=True)                              # real handwritten digits, 8 x 8
order = rng.permutation(len(X))
X, y = X[order] / 16, y[order]
Xa, ya, Xb, yb = X[:1200], y[:1200], X[1200:], y[1200:]

def night(photos):
    """Dim, grainy photos of the same digits"""
    return photos * 0.25 + rng.normal(0, 0.06, photos.shape)

def fit(X, y):
    return LogisticRegression(max_iter=2000).fit(X, y)

Xb_night = night(Xb)
for dark in (0, 60, 300, 600):
    mix = np.r_[night(Xa[:dark]), Xa[dark:]]                     # always 1,200 photos in all
    m = fit(mix, ya)
    print(f"{dark:>3} night photos of 1,200 | day {m.score(Xb, yb):.1%}",
          f"| night {m.score(Xb_night, yb):.1%}")
```
```text
  0 night photos of 1,200 | day 95.5% | night 34.3%
 60 night photos of 1,200 | day 95.3% | night 74.7%
300 night photos of 1,200 | day 95.3% | night 87.1%
600 night photos of 1,200 | day 95.5% | night 88.3%
```

The first 60 night photos gain 40 points at night and cost almost none by day. And note the first row: looking only at the day test, that model seemed perfect.

### Step 3: finding the wrong labels

We get one label in ten wrong on purpose. Then a model gives each photo the probability of the label it received. Mind `cross_val_predict`: it splits the photos into five groups and judges each group with a model trained **on the other four**. A model that has already seen the photo might have learned the error by heart.

```python
wrong = rng.choice(1200, 120, replace=False)                     # one label in ten is wrong
noisy = ya.copy()
noisy[wrong] = (ya[wrong] + rng.integers(1, 10, 120)) % 10

print(f"clean labels {fit(Xa, ya).score(Xb, yb):.1%}",
      f"| with errors {fit(Xa, noisy).score(Xb, yb):.1%}")
model = LogisticRegression(max_iter=2000)
p = cross_val_predict(model, Xa, noisy, cv=5, method="predict_proba")
doubt = p[np.arange(1200), noisy]                                # how plausible is the label given?
suspects = doubt.argsort()                                       # least plausible first
for look in (60, 120, 240):
    print(f"checking {look:>3}: {np.isin(suspects[:look], wrong).sum():>3} errors found,",
          f"at random about {look // 10}")
fixed = noisy.copy()
fixed[suspects[:240]] = ya[suspects[:240]]                       # a person corrects them
print(f"after correcting: {fit(Xa, fixed).score(Xb, yb):.1%}")
```
```text
clean labels 95.5% | with errors 93.0%
checking  60:  60 errors found, at random about 6
checking 120: 113 errors found, at random about 12
checking 240: 119 errors found, at random about 24
after correcting: 95.3%
```

![The ten most doubtful labels: all of them are wrong](figures/suspects.en.svg)

*The photos are the real ones of the dataset, the labels are those we ruined.*

The first 60 suspicious photos are **all** errors. Looking again at 240 out of 1,200 finds 119 of the 120, and the model goes back almost to the level of clean labels. At random you would have found 24.

With real data it will not be so clear-cut, because real errors often fall on ambiguous cases. The method is still the best use of an afternoon.

### Step 4: choosing the photos to label

We start from 20 photos and add 20 at a time, in two ways: at random, or among those on which the model hesitates. To measure hesitation we look at the difference between the first and second answers: if it is small, the model is undecided.

```python
def grow(choose, seed, start=20, batch=20, rounds=9):
    """Label 20 photos at a time; `choose` decides which"""
    r = np.random.default_rng(seed)
    have = list(r.choice(1200, start, replace=False))
    marks = []
    for _ in range(rounds):
        m = fit(Xa[have], ya[have])
        marks.append(m.score(Xb, yb))
        rest = np.setdiff1d(np.arange(1200), have)
        have += list(choose(m, rest, r, batch))
    return marks

def at_random(m, rest, r, n):
    return r.choice(rest, n, replace=False)

def most_doubtful(m, rest, r, n):
    top = np.sort(m.predict_proba(Xa[rest]), axis=1)
    margin = top[:, -1] - top[:, -2]                             # first answer minus second
    near = rest[margin.argsort()[:4 * n]]
    return r.choice(near, n, replace=False)                      # some chance, for variety

curves = {f.__name__: np.mean([grow(f, s) for s in range(8)], 0)
          for f in (at_random, most_doubtful)}
for i in (0, 2, 4, 8):
    print(f"{20 + 20 * i:>3} labels | " + " | ".join(f"{k} {v[i]:.1%}" for k, v in curves.items()))
```
```text
 20 labels | at_random 57.9% | most_doubtful 57.9%
 60 labels | at_random 81.3% | most_doubtful 84.5%
100 labels | at_random 87.6% | most_doubtful 90.6%
180 labels | at_random 90.9% | most_doubtful 94.4%
```

![Choosing which photos to label gives more with the same work](figures/active.en.svg)

*Each curve is the average of eight tries.*

With 100 well-chosen labels you get almost where chance gets with 180. `most_doubtful` does not simply take the most uncertain ones: it draws at random among the first 80. Without this precaution you risk labelling twenty almost identical photos.

### Step 5: the 100% that does not exist

Three hundred videos of ten almost identical frames. We split them into training and test in two ways.

```python
def frames(photo, n=10):
    """Ten frames of one video: almost the same photo, ten times"""
    return photo + rng.normal(0, 0.03, (n, 64))

videos = np.concatenate([frames(p) for p in X[:300]])            # 300 short videos
label, video = np.repeat(y[:300], 10), np.repeat(np.arange(300), 10)

def test_with(in_test):
    m = KNeighborsClassifier(1).fit(videos[~in_test], label[~in_test])
    return m.score(videos[in_test], label[in_test])

print(f"split by frame: {test_with(rng.random(3000) < 0.2):.1%}")
print(f"split by video: {test_with(np.isin(video, rng.choice(300, 60, replace=False))):.1%}")
```
```text
split by frame: 100.0%
split by video: 95.2%
```

![Each row is a video, each rectangle a frame](figures/leak.en.svg)

*On the left each test photo has a twin in training.*

It is called **leakage**: a piece of information from the test escaped into training. The model does not recognise the digit, it recognises the frame. In reality the jump is often much larger than the 5 points here, because real videos have less variety.

The question to ask is: **which group must not be broken up?** Video, patient, machine, day, place. If the model will have to work in a new shop, the test must contain shops never seen.

### Step 6: how large the test must be

You tried 20 photos and it got 18 right. How much can you trust that 90%?

```python
def interval(right, n):
    """95% interval for the true accuracy (Wilson)"""
    z, p = 1.96, right / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half

for n in (20, 100, 1000):
    low, high = interval(0.9 * n, n)
    print(f"90% right on {n:>4} photos: the truth is between {low:.0%} and {high:.0%}")
```
```text
90% right on   20 photos: the truth is between 70% and 97%
90% right on  100 photos: the truth is between 83% and 94%
90% right on 1000 photos: the truth is between 88% and 92%
```

With 20 photos the truth can be between 70% and 97%: it says almost nothing. And this holds **for each condition** you care about. If you want a serious number for the night, you need hundreds of night photos in the test, not twenty.

Run it: `python learn.py run 23`.

## In production

### The tools

**CVAT** and **Label Studio** are open source and can be installed on your own servers. They let you divide the work among several people, have each photo checked by someone who did not annotate it and use a model to propose boxes and masks. With **SAM**, which you will see in the lesson on segmentation, a mask takes a click and a few corrections.

Automatic proposals save a lot of time, but they carry a risk: people in a hurry just confirm. Now and then insert a photo with a proposal that is **wrong on purpose** and see how often it gets corrected.

### The formats

Two are everywhere, and are easily confused:

```json
{"images": [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}],
 "annotations": [{"image_id": 1, "category_id": 3, "bbox": [100, 50, 120, 250]}],
 "categories": [{"id": 3, "name": "car"}]}
```

- **COCO**: one JSON file for the whole dataset. The box is `x, y, width, height` in pixels.
- **YOLO**: one text file per photo. Each row is `class centre_x centre_y width height`, all divided by the sides of the photo. The box above becomes `2 0.25 0.3646 0.1875 0.5208`, if the car is the third class and you count from zero.

After every conversion **draw the boxes on 20 photos** and look at them. It costs five minutes and finds most disasters.

### Synthetic data

When a case is rare or dangerous, images can be generated: with a 3D engine, by pasting cut-out objects onto different backgrounds, or with a generative model. Annotations come perfect and free. Use them to **fill the empty boxes**, mixed with real photos. The test must contain only real photos.

### People, licences, versions

- **Privacy.** Faces and number plates are personal data. In Europe you need a legal basis even to collect them. Often the best solution is to blur them as soon as they arrive, or not to save them at all.
- **Licences.** A photo found on the web is not free just because it is public. Write down where each one comes from and on what terms.
- **Versions.** If the dataset changes, yesterday's results can no longer be compared. Tools such as DVC save a version of the data together with the code.
- **Dataset card.** One page with origin, period, conditions covered, rules used and known limits. In six months you will thank yourself.

## Where it breaks

- **Objects not annotated.** If a photo has five cars and you mark three, the model is punished when it finds the other two. Better to remove the photo than to annotate it halfway.
- **A thousand frames of the same video.** They look like a thousand photos, they are worth ten. Take a frame now and then, from many videos.
- **No empty photos.** If every image contains a defect, the model will learn that there is always a defect.
- **Changing the rules halfway.** The photos labelled earlier must be checked again, otherwise you have two datasets in one.
- **Correcting only the errors of the test.** If you clean the test by looking at where the model is wrong, you end up favouring that model. Check the photos on which it was right too.
- **A single average.** An overall 95% can hide 34% at night. Always report the result by condition.

## Key terms

| Term | What it means |
|---|---|
| Annotation | The right answer written on a photo |
| Guidelines | The rules for annotating, doubtful cases included |
| Cohen's kappa | The agreement between two people, minus that due to chance |
| Condition (*slice*) | A group of photos with something in common, for example night |
| Active learning | Letting the model choose which photos to label |
| Margin | The difference between the model's first and second answers |
| Leakage | Information from the test that ended up in training |
| Synthetic data | Generated images, with annotations already done |
| COCO, YOLO | Two widespread formats for saving annotations |
| Dataset card | A page that says where the data comes from and what its limits are |

## Exercise: Find the photos that are almost the same

Two frames shot a second apart are almost the same photo. If one ends up in training and the other in the test set, the model's mark is inflated and no metric tells you. Write the tool that finds them.

- **`dhash`** sums up a photo in 64 true/false values: it shrinks it to 8 rows and 9 columns, then asks each cell "is the one on your right brighter?". Two almost identical photos give almost identical answers. *Hint: average the pixels of each block with `gray[r0:r1, c0:c1].mean()`; `np.linspace` gives you the edges of the blocks.*
- **`groups`** puts connected photos together. If A resembles B, and B resembles C, all three go in the same group, even if A and C are different. *Hint: start from a photo without a group, find its neighbours, then the neighbours of the neighbours, until none are left. A list of photos "to visit" is enough.*
- **`leaks`** lists the test photos that have a near-copy in training. *Hint: for each test photo count how many values differ from each training one, and look at the minimum.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 23
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Two people agree on 170 photos out of 200. By chance they would on 150. What is kappa? *Hint: first turn the two numbers into percentages.*
2. **More believable errors.** In step 3 make mistakes only between similar digits, for example 3 with 8 and 1 with 7. How many errors do you find by looking at 240 photos again? *Hint: use a dictionary that says what each digit is confused with.*
3. **Another mix.** In step 4 start from an initial group without any 5. Which strategy finds out first? *Hint: count how many 5s are in `have` at each round.*
4. **Converting a box.** Write the function that goes from COCO to YOLO, and check it with the example in the lesson. *Hint: first the centre, then divide by the sides of the photo.*

**Done when** you have written the guidelines for an ambiguous case, for example "untidy room", had 50 photos annotated by two people, and kappa exceeds 0.7 after at most three revisions of the rules.

## Check your understanding

**1. Two people give the same answer 94% of the time, but kappa is 0. How is that possible?**

- **A.** Kappa was computed wrongly
- **B.** The defect is rare, and one of them always says "no defect"
- **C.** The two people are very good

<details>
<summary>Answer</summary>

**B.** With rare defects you agree almost always even without looking. Kappa removes exactly the agreement you would get by chance.

</details>

**2. You have 1,200 day photos and the model does badly at night. What pays off?**

- **A.** Collecting another 1,200 day photos
- **B.** Changing architecture
- **C.** Adding a few dozen night photos and measuring again

<details>
<summary>Answer</summary>

**C.** In the example of the lesson 60 night photos out of 1,200 took the result from 34% to 75%.

</details>

**3. How do you find the wrong labels without looking at them all again?**

- **A.** You look first at those that a model, trained on the other photos, finds implausible
- **B.** You look at the first ones in the folder
- **C.** You throw away the smallest classes

<details>
<summary>Answer</summary>

**A.** It must be a model that did not see that photo in training, otherwise it may have learned the error by heart.

</details>

**4. You split the frames of 300 videos at random and get 100%. What do you think?**

- **A.** The model is ready
- **B.** Almost identical frames ended up in both training and test
- **C.** You need more frames

<details>
<summary>Answer</summary>

**B.** It is leakage: the model has already seen the answer. You must split by video.

</details>

**5. Why should the test set not be chosen with active learning?**

- **A.** Because it costs too much
- **B.** Because it would be too small
- **C.** Because it would contain only hard cases and would not look like the real work

<details>
<summary>Answer</summary>

**C.** The test must answer the question "how often will it be wrong in production?", so it must be drawn at random from there.

</details>

## Go deeper

- [CVAT: open source annotation tool](https://docs.cvat.ai/)
- [Datasheets for Datasets](https://arxiv.org/abs/1803.09010)
- [Confident Learning: Estimating Uncertainty in Dataset Labels](https://arxiv.org/abs/1911.00068)

---

[← 22. Precision, recall and the other metrics](../../03-classifying-images/22-classification-metrics/README.md) &nbsp;·&nbsp; [24. Object detection: finding objects and saying where they are →](../24-object-detection/README.md)
