[Computer Vision Engineer from scratch](../../../README.md) / [MLOps: making the system last](../README.md)

# MLOps: keeping a model alive for years

Putting a model online is the beginning. You build the complete cycle in miniature: versions of data and models, rules for retraining, promotion, rollback and the way back from an answer to the data.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/53-mlops/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/mlops)

## Why you need it

A company has a model that reads the digits handwritten on forms. One person trained it, on their laptop, two years ago. It worked at 93%. Today customers complain. The questions arrive one after another:

- *Which data was it trained on?* There is a folder called `final_data_v2_ok`.
- *Can we make it again?* The person who made it has changed jobs.
- *When did it start getting worse?* Nobody knows.
- *Can we go back to the previous version?* Which previous version?

None of these questions is about the mathematics of the model. They are about everything around it, and it is called **MLOps**: the set of practices for building, releasing and keeping models going. The name joins *machine learning* and *operations*, the work of those who keep systems running.

You have already built many of the pieces: pipelines, experiment tracking, containers, CI/CD, drift monitoring. In this lesson you put them together in a single cycle, in miniature, and see what happens in two years of a model's life.

## How it works

### Three things that change

In a normal program the code changes. If the code is the same, the program does the same things. With machine learning three things change:

| What changes | Example | What you need |
|---|---|---|
| The code | A new transformation of the images | Git, as always |
| The data | 200 more photos, a corrected label | A version for data too |
| The world | The camera gets dirty, customers change | Someone who keeps checking |

The third is the most treacherous: **a model gets worse even if nobody touches it.**

### The cycle

![A model online is a loop that never stops](figures/cycle.en.svg)

*Each step leaves a trace that the next one needs.*

The point is not to automate everything. It is that each step can be repeated, checked and undone.

### Versioning data

Saving a copy of the data at every change costs too much space, and a `v2` folder does not say what changed. The solution is the **hash**: a function that reduces a file, as large as you like, to a short code. If even a single byte changes, the code changes completely. It is the fingerprint of the file.

A dataset becomes a list: file name, fingerprint. The fingerprint of the list is the version of the dataset. With two lists you know at once what was added, removed or modified, and equal files are stored only once.

### The recipe of a model

A model is the result of three ingredients:

$$\text{model} = \text{training}(\text{code},\ \text{data},\ \text{settings})$$

If you keep the three versions, you can make it again. If one is missing, you have a file of weights that nobody will ever be able to explain.

### The registry

The **model registry** is the archive of ready models, numbered, each with its card. The useful part is the **aliases**, names that can be moved. The application always asks for `champion`. Today `champion` is version 1, tomorrow 3. If 3 causes problems, you put it back on 1 in a second, without releasing the application again.

### When to retrain

There are three strategies:

- **by calendar**: every month, every six months. Easy to organise;
- **when data arrives**: every 5,000 new labels, for example;
- **when a signal gets worse**: accuracy or the average confidence of the model drops.

Retraining has a cost: someone must label, something can go wrong. We measure it shortly.

## Build it

### Step 1: the fingerprint of a dataset

We use the small photos of digits from scikit-learn. `stamp` computes the fingerprint with SHA-256 and keeps the first 8 characters. Between January and February 200 photos arrive, and someone corrects a label.

```python
import hashlib
import json

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

def stamp(*things):
    """A short code that changes if even one byte changes"""
    h = hashlib.sha256()
    for t in things:
        is_photo = isinstance(t, np.ndarray)
        h.update(t.tobytes() if is_photo else json.dumps(t, sort_keys=True).encode())
    return h.hexdigest()[:8]

X, y = load_digits(return_X_y=True)
X = X / 16                                                       # 8 x 8 photos of digits
photos = {f"img_{i:04}.png": (X[i], int(y[i])) for i in range(len(X))}

def snapshot(photos):
    """The version of a dataset: one stamp per photo with its label, and one for the whole list"""
    files = {name: stamp(x, label) for name, (x, label) in photos.items()}
    return {"version": stamp(files), "files": files}

def changes(old, new):
    a, b = old["files"], new["files"]
    return {"added": len(b.keys() - a.keys()), "removed": len(a.keys() - b.keys()),
            "modified": sorted(k for k in a.keys() & b.keys() if a[k] != b[k])}

january = snapshot({k: v for k, v in photos.items() if k < "img_0600"})
fixed = {k: v for k, v in photos.items() if k < "img_0800"}
fixed["img_0123.png"] = (fixed["img_0123.png"][0], 9)            # someone corrects a label
february = snapshot(fixed)
print("january ", january["version"], len(january["files"]), "photos")
print("february", february["version"], len(february["files"]), "photos", changes(january, february))
```
```text
january  2d3dc430 600 photos
february d0e44e97 800 photos {'added': 200, 'removed': 0, 'modified': ['img_0123.png']}
```

A single corrected label out of 800, and we see it by name: `img_0123.png`. In a folder nobody would have noticed.

### Step 2: the recipe and the result

`train` returns the model together with its card. Note `sorted(photos)`: the order of the files can change from one computer to another, and the result with it.

```python
def train(photos, C=0.1, seed=0):
    names = sorted(photos)                                       # always in the same order
    x, t = np.stack([photos[n][0] for n in names]), np.array([photos[n][1] for n in names])
    model = LogisticRegression(C=C, max_iter=500, random_state=seed).fit(x, t)
    recipe = {"data": snapshot(photos)["version"], "code": "a41f9c",
              "settings": {"C": C, "seed": seed}}
    return model, recipe | {"recipe": stamp(recipe), "weights": stamp(model.coef_.round(6))}

first = {k: v for k, v in photos.items() if k < "img_0600"}
for name, card in (("monday ", train(first)[1]), ("tuesday", train(first)[1]),
                   ("other C", train(first, C=1)[1])):
    print(name, {k: card[k] for k in ("data", "recipe", "weights")})
```
```text
monday  {'data': '2d3dc430', 'recipe': 'df49190e', 'weights': 'a489f91d'}
tuesday {'data': '2d3dc430', 'recipe': 'df49190e', 'weights': 'a489f91d'}
other C {'data': '2d3dc430', 'recipe': 'ff4f1092', 'weights': '7e79f957'}
```

![Same ingredients, same model](figures/recipe.en.svg)

*Monday and Tuesday give identical weights. Change one setting and everything changes.*

With a logistic regression the weights come out equal to the last digit. With a network on a GPU they do not: some parallel operations add up in a different order. In that case the realistic goal is another one, that is to get **the same performance** with the same ingredients.

### Step 3: the world changes

We simulate a camera that ages: every month a little less light, and a stain growing on the right side of the lens. The model is always the same.

```python
rng = np.random.default_rng(0)
LAST = 24                                                        # months of life of the product

def camera(month, n=300):
    """Photos of that month: the light gets weaker and a stain grows on the right of the lens"""
    i = rng.choice(len(X), n, replace=False)
    stain = np.tile(np.linspace(0, 1, 8) ** 2, 8) * 0.05 * month
    return X[i] * (1 - 0.02 * month) + stain + rng.normal(0, 0.1, (n, 64)), y[i]

def score(model, month):
    x, t = camera(month, 1000)
    return model.score(x, t)

start = LogisticRegression(C=0.1, max_iter=500).fit(*camera(0, 1000))
by_month = {m: f"{score(start, m):.0%}" for m in (0, 6, 12, 18, 24)}
print("never touched again, right answers by month:", by_month)
```
```text
never touched again, right answers by month: {0: '93%', 6: '93%', 12: '85%', 18: '72%', 24: '56%'}
```

![A model nobody touches gets worse on its own](figures/drift.en.svg)

*For six months nothing happens. This is why nobody checks.*

### Step 4: how often to retrain?

We try four rules for two years. Each training needs 1,000 new photos with labels. The last rule is the most interesting: it looks at the **average confidence** of the model, which is computed without labels, and retrains when it drops by 8 points.

```python
def life(when):
    """Two years with a rule for retraining. Every training costs 1,000 photos to label"""
    model, seen, done, last = start, [], [], 0
    base = start.predict_proba(camera(0)[0]).max(1).mean()       # average confidence when new
    for month in range(1, LAST + 1):
        x, t = camera(month)
        seen.append(model.score(x, t))
        sure = model.predict_proba(x).max(1).mean()              # no labels needed to know this
        if when(month, last, base - sure):
            model = LogisticRegression(C=0.1, max_iter=500).fit(*camera(month, 1000))
            base = model.predict_proba(camera(month)[0]).max(1).mean()
            last = month; done.append(month)
    return np.mean(seen), min(seen), done

rules = {"never": lambda month, last, drop: False,
         "every month": lambda month, last, drop: True,
         "every 6 months": lambda month, last, drop: month - last >= 6,
         "when confidence drops": lambda month, last, drop: drop > 0.08}
two_years = {name: life(rule) for name, rule in rules.items()}
for name, (average, worst, done) in two_years.items():
    print(f"{name:<22} average {average:.1%}, worst month {worst:.0%},",
          f"photos to label {1000 * len(done):,}")
```
```text
never                  average 81.0%, worst month 49%, photos to label 0
every month            average 92.1%, worst month 88%, photos to label 24,000
every 6 months         average 91.9%, worst month 87%, photos to label 4,000
when confidence drops  average 91.6%, worst month 87%, photos to label 3,000
```

![Retraining more often costs a lot and helps little](figures/policies.en.svg)

*Between three trainings and twenty-four there is half a point of difference.*

Doing nothing is expensive: in the worst month the model is wrong one time in two. But retraining every month costs 24,000 labels and yields half a point more than retraining three times. The right rule depends on how fast your world changes, and you find it out with a simulation like this one on your past data.

Be careful with confidence, though: it is a clue. A model can be very sure and wrong, so every now and then you still need real labels.

### Step 5: the whole cycle, with an accident

`Registry` numbers the models, moves the aliases and writes a diary. `cycle` does the whole chain: trains, examines, decides. At the end of the first year 800 new photos arrive, but whoever labelled them got them wrong 70% of the time. Let us see whether the system notices.

```python
class Registry:
    """Numbered models with their card. Two names move: champion is the one in use"""
    def __init__(self): self.models, self.names, self.diary = {}, {}, []
    def add(self, model, card):
        n = len(self.models) + 1
        self.models[n] = (model, card)
        return n
    def point(self, name, n, why):
        self.diary.append((name, self.names.get(name), n, why))
        self.names[name] = n
    def back(self, name="champion"):
        old = next(before for who, before, _, _ in reversed(self.diary) if who == name)
        self.point(name, old, "rollback")
    def get(self, name="champion"): return self.models[self.names[name]]

def cycle(reg, photos, exam, why):
    """Train, examine, decide: the whole chain, with nobody typing commands"""
    n = reg.add(*train(photos))
    x, t = exam
    new = reg.models[n][0].score(x, t)
    old = reg.get()[0].score(x, t) if "champion" in reg.names else 0
    if new > old + 0.01:
        reg.point("champion", n, why)
        return f"version {n}: {old:.1%} -> {new:.1%}, promoted"
    return f"version {n}: {old:.1%} -> {new:.1%}, refused"

def collect(month, n, prefix, spoiled=0.0):
    x, t = camera(month, n)
    t = np.where(rng.random(n) < spoiled, (t + 1) % 10, t)       # labels written wrong
    return {f"{prefix}_{i:04}.png": (x[i], int(t[i])) for i in range(n)}

reg, data = Registry(), collect(0, 800, "m00")
print(cycle(reg, data, camera(0, 1000), "first release"))
exam = camera(12, 1000)
broken = data | collect(12, 800, "m12", spoiled=0.7)
print(cycle(reg, broken, exam, "one year later"))
data = data | collect(12, 800, "m12")
print(cycle(reg, data, exam, "one year later, labels checked"))
reg.back()
print("in use after the rollback:", reg.names, "|", len(reg.diary), "lines in the diary")
```
```text
version 1: 0.0% -> 92.8%, promoted
version 2: 86.4% -> 81.0%, refused
version 3: 86.4% -> 94.6%, promoted
in use after the rollback: {'champion': 1} | 3 lines in the diary
```

![Version 2 never reached the users](figures/registry.en.svg)

*The diary tells who was in use, when and why.*

The comparison is made **on the same exam**, with photos from now and checked labels. The old model, which a year earlier scored 92.8%, now scores 86.4%. Version 2 drops to 81% and is refused. Version 3, with the labels fixed, reaches 94.6%.

If the exam had used the same wrong labels, version 2 would have looked excellent. **The exam must be independent of the training**, including the people who label.

### Step 6: from an answer to the data, and back

**Lineage** is the chain that connects data, code, model and answers. You walk along it in two directions.

```python
log = []
sets = {snapshot(d)["version"]: snapshot(d)["files"] for d in (broken, data)}
reg.point("champion", 3, "back to the good one")

def answer(x):
    model, card = reg.get()
    digit = int(model.predict([x])[0])
    out = {"id": len(log) + 1, "version": reg.names["champion"], "digit": digit}
    log.append(out | {"photo": stamp(x)})
    return out

print(answer(camera(12, 1)[0][0]))
card = reg.models[log[-1]["version"]][1]
print("backwards: answer 1 <- version", log[-1]["version"], "<- code", card["code"],
      "<- data", card["data"], f"({len(sets[card['data']])} photos)")
gone = "m12_0007.png"
print("forwards:", gone, "is inside versions",
      [n for n, (_, c) in reg.models.items() if gone in sets.get(c["data"], {})])
```
```text
{'id': 1, 'version': 3, 'digit': 4}
backwards: answer 1 <- version 3 <- code a41f9c <- data 9ff83079 (1600 photos)
forwards: m12_0007.png is inside versions [2, 3]
```

![The chain can be walked both ways](figures/trace.en.svg)

*Backwards to explain, forwards to know who is involved.*

- **Backwards:** "why did it answer 4 to this customer?". Version 3, code a41f9c, those 1,600 photos.
- **Forwards:** "this photo must be deleted, where did it end up?". In versions 2 and 3.

The price is writing one line for each answer. What goes in the log is the fingerprint of the photo, not the photo: so you can recognise it without keeping it.

### Step 7: are we improving as a team?

Last, we measure the process. Once a version is ready, how long does it wait? How many releases break something? How long does it take to recover? They are the questions of the **DORA** metrics, born for normal software.

```python
releases = [  # ready on day, online on day, broke something?, hours to fix it
    (0, 9, False, 0), (12, 30, True, 52), (40, 44, False, 0), (50, 51, False, 0),
    (55, 56, True, 1), (60, 60, False, 0), (63, 64, False, 0), (70, 70, False, 0)]
for name, part in (("first four", releases[:4]), ("last four ", releases[4:])):
    wait = np.median([b - a for a, b, _, _ in part])
    broke = [h for _, _, bad, h in part if bad]
    print(f"{name}: one every {(part[-1][1] - part[0][1]) / 3:.0f} days, waiting {wait:.1f} days,",
          f"broken {len(broke) / len(part):.0%}, back in {np.mean(broke):.0f} h")
```
```text
first four: one every 14 days, waiting 6.5 days, broken 25%, back in 52 h
last four : one every 5 days, waiting 0.5 days, broken 25%, back in 1 h
```

Releases that break something are still one in four. But now you go back in an hour instead of two days, because there is the rollback. With four releases per group the numbers are only indicative: look at them as a trend, over months.

Run it: `python learn.py run 53`.

## In production

### The tools, one piece at a time

| Piece | Common tools | The minimum to start |
|---|---|---|
| Data versions | DVC, lakeFS, versioned tables such as Delta and Iceberg | A list of fingerprints in Git |
| Experiments | MLflow, Weights & Biases | MLflow locally |
| Model registry | MLflow, the cloud registries | A numbered folder plus a file with the aliases |
| Pipelines | Airflow, Prefect, Dagster, Kubeflow | A script started at a fixed time |
| Release | GitHub Actions, GitLab CI | The same thing |
| Monitoring | Prometheus and Grafana, Evidently | One check a day and an email |

With DVC large files stay in a storage, for example S3, and only the fingerprint ends up in Git:

```bash
dvc init
dvc add data/photos                    # writes data/photos.dvc: a few lines with the fingerprint
git add data/photos.dvc data/.gitignore
git commit -m "800 photos, label of img_0123 fixed"
dvc push                               # the photos go to the shared storage

git checkout v1.2 && dvc checkout      # code and data as they were in version 1.2
```

With MLflow aliases work like ours:

```python
import mlflow
from mlflow import MlflowClient

client = MlflowClient()
client.set_registered_model_alias("digits", "champion", 3)       # version 3 is now in use
model = mlflow.pyfunc.load_model("models:/digits@champion")      # what the application asks for
```

### What level are you at?

A widely used scale, proposed by Google, has three steps:

- **Level 0, everything by hand.** Notebooks, a file of weights handed to the developers. A few updates a year, no checks after release.
- **Level 1, the pipeline is automatic.** You no longer hand over a model, but the process that produces it. Training starts again on its own with new data.
- **Level 2, changing the pipeline is automatic too.** Every change to the code goes through tests and CI/CD. It is for those with many models and many people.

**Not everyone must reach level 2.** A model updated twice a year is perfectly fine with a script, a registry and a monthly check. Start from the problem that hurts most.

### The order I recommend

1. Training starts with **a single command**, on a clean computer.
2. Data, code and settings of each model are written down somewhere.
3. There is a fixed exam, and a new model goes online only if it passes.
4. You can go back in five minutes, and **you have tried it**.
5. A warning arrives when quality drops.
6. Only now, automatic training.

Many do the opposite: they start from point 6 and automatically release models that nobody checks.

### Who does what

People change, models stay. Every model in use needs **a person's name** as its owner, and a page that answers a few questions: what it is for, which data it is made with, where it is wrong, how to switch it off, who to call at night. This last part is called a **runbook**.

### A case, from start to finish

The company with the forms. The case and the numbers are made up, the steps are the typical ones.

1. **First week, archaeology.** Half the data is found. The original model cannot be made again: it becomes version 1, with an honest note.
2. **Second week, the exam.** 1,000 recent forms, read by two people. The model in use scores 86%, not the 93% written in the documentation.
3. **Third week, a single command.** Data with DVC, experiments and registry with MLflow, everything in a container.
4. **Fourth week, the new model.** 95% on the exam. It goes online for 10% of the forms, then for all.
5. **After three months** the average confidence drops suddenly. It is not the model: one office has changed its scanner. 500 forms are collected from there and the model is retrained.
6. **After a year:** five updates, one rollback that took 4 minutes, no phone calls to the person who changed jobs.

## Where it breaks

- **Buying the platform before having the problem.** Six new tools for a single model become six things to maintain. Add one when you feel the lack of it.
- **Versioning the data and not the labels.** The photos are the same, the labels change every week. The fingerprint must include both.
- **A rollback never tried.** The day you need it you find out that the old version wants a different input format. Try it every few months.
- **Going back with the model only.** If the data preparation changed too, they must go back together.
- **The model that trains on its own answers.** If its predictions become tomorrow's labels, mistakes are reinforced at every turn. Some of the labels must come from people.
- **Warnings nobody reads.** Ten emails a day are the same as none. Every warning must have a recipient and an action.

## Key terms

| Term | What it means |
|---|---|
| MLOps | The practices for building, releasing and keeping models going |
| Hash | A short code that changes if the file changes: its fingerprint |
| Data version | The fingerprint of all the files and labels at a certain moment |
| Model registry | The archive of ready models, numbered and with a card |
| Alias | A name that can be moved from one version to another |
| Champion | The model in use; the one that wants to replace it is called challenger |
| Lineage | The chain that connects data, code, model and answers |
| Rollback | Going back to the previous version |
| DORA | Measures of how often, how fast and how well you release |
| Runbook | The instructions for when something breaks |

## Exercise: A registry that can go back

Build the heart of an MLOps system: data versions, a model registry, a gate and the chain that connects everything.

- **`fingerprint`** reduces a dataset to a short code. The same content must give the same code, whatever the order of the files. *Hint: sort the names, and give `hashlib.sha256` the name and content of each. Put the length before each piece, otherwise "ab" + "c" and "a" + "bc" look the same.*
- **`changes`** says what was added, removed and modified. *Hint: work with the sets of the names.*
- **`Registry.register`** and **`Registry.champion`** number the versions and say which one is in use. *Hint: keep a `history` list of the versions put in use. The last one is the current one.*
- **`Registry.promote`** puts a version in use only if it beats the current one by at least `margin`. The first model always passes.
- **`Registry.rollback`** goes back to the version used before. Doing it twice in a row must go back by two, not bounce. *Hint: remove the last item from `history`.*
- **`Registry.affected_by`** says which versions were trained with a certain file. *Hint: it is the question you get when someone asks you to delete their data.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 53
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **The fingerprint.** Change a single pixel of a photo and compute `stamp` again. How many of the 8 characters change? *Hint: it is on purpose, two almost equal files must have very different fingerprints.*
2. **A fifth rule.** Retrain every six months **or** when confidence drops. How many labels does it cost, and how much does it yield? *Hint: it is one more line in `rules`, with an `or`.*
3. **A sudden jump.** Change `camera` so that in month 10 the light suddenly drops by 40%. Which of the rules notices first? *Hint: look at the worst month, not the average.*
4. **Really deleting.** Write a function that, given the name of a photo, removes it from the data, retrains and moves the alias, but only if the exam goes well. *Hint: you already have all the pieces, they are `cycle` and the lineage.*

**Done when** a model of yours can be made again with a single command on another computer, has a card with data, code and settings, is refused if it gets worse, and you have timed a rollback in under five minutes.

## Check your understanding

**1. You saved the code and the weights of the model, but you do not know which data it was trained on. What do you lose?**

- **A.** Nothing, the weights are enough
- **B.** The possibility of making it again and explaining its mistakes
- **C.** Only a little disk space

<details>
<summary>Answer</summary>

**B.** A model is the result of code, data and settings. If one is missing, you can no longer rebuild it.

</details>

**2. A new model arrives automatically every night. When should it go online?**

- **A.** Always, it is more recent
- **B.** Never without a meeting
- **C.** When it beats the one in use on the same exam

<details>
<summary>Answer</summary>

**C.** More recent does not mean better: in the lesson wrong labels take it from 86.4% down to 81%.

</details>

**3. What is a name such as "champion" for in the model registry?**

- **A.** To change the model in use, or go back, without touching the application
- **B.** To give a prize to the best model
- **C.** To compress the weights

<details>
<summary>Answer</summary>

**A.** The application always asks for "champion". You decide which version it stands for.

</details>

**4. In the simulation, retraining every month gives 92.1% and every six months 91.9%. What do you choose?**

- **A.** Every month, it is higher
- **B.** It depends on the cost: 24,000 photos to label against 4,000
- **C.** Never, the difference is small

<details>
<summary>Answer</summary>

**B.** Two tenths of a point in exchange for 20,000 more labels. It is almost never worth it.

</details>

**5. A customer asks you to delete their photos. What is the first thing you need to know?**

- **A.** How large they are
- **B.** How many people use the model
- **C.** Which versions of the data and which models they ended up in

<details>
<summary>Answer</summary>

**C.** Without lineage you cannot answer, and you do not even know which models to make again.

</details>

## Go deeper

- [Google Cloud: MLOps levels and pipelines](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
- [DVC: data versioning](https://dvc.org/doc/start/data-management/data-versioning)
- [DORA: software delivery metrics](https://dora.dev/guides/dora-metrics/)

---

[← 52. Drift: noticing that the world has changed](../52-drift-monitoring/README.md) &nbsp;·&nbsp; [54. Reading a paper and redoing its experiment →](../../09-towards-a-senior-role/54-reading-papers/README.md)
