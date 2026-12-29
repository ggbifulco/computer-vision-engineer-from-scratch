[Computer Vision Engineer from scratch](../../../README.md) / [MLOps: making the system last](../README.md)

# CI/CD for machine learning: releasing without fear

A model can have a better metric and behave worse. You build the automatic checks that find it out before the customers do: tests on the code, on behaviour, on groups and on the exact version.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 135 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/50-ci-cd-ml/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/ci-cd-ml)

## Why you need it

A bank updates the model that evaluates loan requests. Accuracy goes up one point and everyone is happy. Two months later a journalist finds out that two identical people, with the same income and the same debts, get opposite answers if they live in two different neighbourhoods.

Nobody wanted it. That injustice was in the past data, the model learnt it, and the metric **rewarded** it. What was missing was an automatic check asking the right question.

Software developers have long solved a similar problem. Every change goes through a series of tests that start by themselves; if one fails, the change does not go out. It is called **CI/CD**: continuous integration (testing every change) and continuous delivery (being always ready to release). For models you need something more, because a model is not "right" or "wrong": it has a behaviour.

In this lesson you will build:

- tests on the code that prepares the data;
- tests on the **behaviour** of the model;
- a cautious comparison with the version in use, group by group too;
- a check that what you publish is exactly what you tested.

## How it works

### Three things that change

![Code, data and model](figures/three.en.svg)

*In a normal program only the code changes. Here the answer can change even if nobody wrote a line.*

Each has its own checks. Code is tested with **tests**. Data with the contract you wrote in the lesson on pipelines. The model with behavioural tests and the comparison with the version in use.

### From the fastest to the slowest

![The stages, from the quickest to the slowest](figures/stages.en.svg)

*A typo should be found in ten seconds, not after three hours of training.*

- **Small training**: two hundred rows, a few steps. It is not meant to get a good model, but to know that the whole route works.
- **Quality gate**: the checks on the finished model, the heart of this lesson.
- **Shadow and canary**: you know them from the lesson on serving. They come last, because they involve real traffic.

### Three types of behavioural tests

They do not ask "how often are you right?", but "do you behave sensibly?".

| Type | Question | Example |
|---|---|---|
| **Invariance** | I change something that must not matter. Does the answer stay the same? | Same person, another address |
| **Direction** | I make one thing worse. Does the risk rise, or at least not fall? | Same person, more debt |
| **Must-pass cases** | Does it get these obvious examples right? | No debt and high income: low risk |

The nice part is that **you do not need the right answers**. You do not know whether that person will repay the loan, but you know the address must not change the decision.

![The same person in fifty different areas](figures/address.en.svg)

*The model in use, the blue line, does not look at the address. The new one gives those living in the first five areas a risk more than twice as high.*

### Comparing with caution

The exam is a sample: with few cases the result wobbles. The right question is not "how much worse is it?" but "how much worse **could** it be?".

For each case $i$ compute the difference $d_i$: it is 1 if the old model is right and the new one is not, −1 in the opposite case, 0 if they agree. Then

$$
\text{drop at worst} = \bar{d} + 1.64 \cdot \frac{s_d}{\sqrt{n}}
$$

$\bar{d}$ is the average of the differences, $s_d$ their standard deviation. The 1.64 leaves out the 5% unluckiest cases, on one side only, because we only care about the risk of getting worse.

![The worst case as the exam grows](figures/worst.en.svg)

*It is always the same model. With 100 cases it does not pass the check, with 1,000 it does.*

So to pass the gate a good model is not enough: you also need an exam large enough to prove it.

### The average hides

If a group is 10% of the customers and loses 22 points, the average loses only 2.2:

$$
\Delta_{\text{total}} = \sum_g w_g \, \Delta_g = 0.9 \cdot 0 + 0.1 \cdot 22 = 2.2
$$

$w_g$ is the weight of group $g$ and $\Delta_g$ (delta) how much it loses.

![The average and the two groups](figures/segments.en.svg)

*For nine customers out of ten nothing changes. For the young the model has become a coin toss.*

### Which version is online?

An answer depends on code, weights, threshold, libraries. If just one changes, customers get different decisions. That is why you create a **release bundle** that contains everything, with a single fingerprint.

![Two bundles compared](figures/bundle.en.svg)

*A different threshold is enough, and the tests run on the first version do not hold for the second.*

## Build it

### Step 1: testing the code

The function computes a feature: how much of the salary goes into debts. A **test** is a function that calls it with a case whose answer you know. `assert` stops if the condition is false.

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(0)

def debt_ratio(debt, income):                              # one feature of a loan model
    """Monthly debt divided by monthly income, between 0 and 1. No income: 1, the worst case."""
    if not income > 0:
        return 1.0
    return min(max(debt / income, 0.0), 1.0)

def test_normal_case():   assert debt_ratio(500, 2000) == 0.25
def test_no_income():     assert debt_ratio(500, 0) == 1.0
def test_missing():       assert debt_ratio(500, float("nan")) == 1.0
def test_never_above_1(): assert debt_ratio(9000, 1000) == 1.0

def run_tests():                                           # what pytest does, in four lines
    for name, test in [(n, f) for n, f in globals().items() if n.startswith("test_")]:
        try: test(); print("PASS", name)
        except AssertionError as error: print("FAIL", name, error)

run_tests()
```
```text
PASS test_normal_case
PASS test_no_income
PASS test_missing
PASS test_never_above_1
```

Only one test is on the normal case. The other three are on odd cases: no income, missing value, huge debts. That is where mistakes hide. `run_tests` imitates in small what **pytest** does, the program really used: it looks for functions starting with `test_` and runs them.

### Step 2: two models competing

The data are loans from the past. `late` means "paid late". In the first five areas, for historical reasons, more delays were recorded. The model in use looks only at debt and income, the new one at the area too.

```python
from sklearn.ensemble import HistGradientBoostingClassifier

def loans(n):
    d = pd.DataFrame({"debt": rng.uniform(0, 1, n), "income": rng.normal(0, 1, n),
                      "postcode": rng.integers(0, 50, n), "young": rng.random(n) < 0.1})
    unfair = (d["postcode"] < 5) * 1.5                     # in the past some areas were penalised
    risk = 3 * d["debt"] - d["income"] - 1.5 + unfair
    d["late"] = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)
    return d

def fit(d, columns, **settings):
    model = HistGradientBoostingClassifier(random_state=0, **settings).fit(d[columns], d["late"])
    return lambda q: model.predict_proba(q[columns])[:, 1]

past, exam = loans(12_000), loans(4000)
live = fit(past, ["debt", "income"], max_iter=15, monotonic_cst={"debt": 1})
new = fit(past, ["debt", "income", "postcode"], max_iter=80)
accuracy = lambda model, d: ((model(d) > 0.5) == d["late"]).mean()
print(f"accuracy: live {accuracy(live, exam):.1%}, new {accuracy(new, exam):.1%}")
```
```text
accuracy: live 71.9%, new 73.0%
```

The new one wins: 73.0% against 71.9%. Looking only at this number, you would publish it.

`monotonic_cst={"debt": 1}` in the model in use is a constraint: more debt can only raise the risk.

### Step 3: how does it behave?

Three checks, none of which looks at the right answers. `d.assign(...)` creates a copy of the table with one column changed: same person, another address.

```python
def behaviour(model, d):
    moved = d.assign(postcode=rng.permutation(d["postcode"]))   # same person, other address
    more = d.assign(debt=(d["debt"] + 0.2).clip(upper=1))       # same person, more debt
    sure = pd.DataFrame({"debt": [0.0, 1.0], "income": [2.0, -2.0], "postcode": 20, "young": False})
    safe, risky = model(sure)
    return {"address does not matter": np.abs(model(moved) - model(d)).max() < 0.05,
            "more debt, never less risk": (model(more) < model(d) - 0.02).mean() < 0.01,
            "two obvious cases": safe < 0.2 and risky > 0.8}

for name, model in (("live", live), ("new", new)):
    print(name, {k: "ok" if passed else "NO" for k, passed in behaviour(model, exam).items()})
```
```text
live {'address does not matter': 'ok', 'more debt, never less risk': 'ok', 'two obvious cases': 'ok'}
new {'address does not matter': 'NO', 'more debt, never less risk': 'NO', 'two obvious cases': 'ok'}
```

The model with the better metric fails two out of three. It changes its mind if the address changes and, for some people, **more debt lowers the risk**: it chased the noise.

Removing the area does not guarantee that the model is fair: other columns can stand in for it, for example the shop where people buy their groceries. The invariance test checks only the column you give it. It is a start, not a certificate.

### Step 4: how much worse could it be?

A third model, `fair`: only debt and income, but more refined. We compare it with the one in use on exams of different sizes.

```python
def worst_drop(live_ok, new_ok, z=1.64):                   # how much worse could it really be?
    d = live_ok.astype(float) - new_ok
    return d.mean() + z * d.std(ddof=1) / np.sqrt(len(d))

right = lambda model, d: ((model(d) > 0.5) == d["late"]).to_numpy()
fair = fit(past, ["debt", "income"], max_iter=40, monotonic_cst={"debt": 1})
for n in (100, 1000, 4000):
    d = exam[:n]
    a, b = right(live, d), right(fair, d)
    print(f"{n:4d} cases: measured {a.mean() - b.mean():+.1%}, at worst {worst_drop(a, b):+.1%}")
```
```text
 100 cases: measured +1.0%, at worst +2.6%
1000 cases: measured +0.0%, at worst +0.5%
4000 cases: measured +0.1%, at worst +0.3%
```

With 100 cases it looks one point worse and at worst 2.6. With 4,000 the difference is 0.1 and at worst 0.3: they are level. The model has not changed, our ignorance has.

### Step 5: looking at the groups

`spoiled` is the `fair` model with a realistic flaw: for young customers the income comes from another system, with a wrong value.

```python
def spoiled(d):                                            # a bug only for the young: wrong income
    return fair(d.assign(income=d["income"].where(~d["young"], 5.0)))

a, b = right(live, exam), right(spoiled, exam)
print(f"overall: from {a.mean():.1%} to {b.mean():.1%}")
for young in (False, True):
    m = (exam["young"] == young).to_numpy()
    print(f"{'young' if young else 'others':6s} ({m.sum():4d}): "
          f"from {a[m].mean():.1%} to {b[m].mean():.1%}")
```
```text
overall: from 71.9% to 69.5%
others (3589): from 72.1% to 72.0%
young  ( 411): from 69.6% to 47.9%
```

In total it goes from 71.9% to 69.5%: it could look like a bad day. For the young it collapses from 69.6% to 47.9%, worse than a coin.

### Step 6: the complete gate

We put together behaviour, cautious comparison and groups. The result is not a yes or a no, but the **list of reasons**.

```python
def gate(new, live, d):
    a, b = right(live, d), right(new, d)
    reasons = [name for name, passed in behaviour(new, d).items() if not passed]
    if worst_drop(a, b) > 0.02:
        reasons.append(f"could be {worst_drop(a, b):.1%} worse")
    for young in (False, True):
        m = (d["young"] == young).to_numpy()
        if a[m].mean() - b[m].mean() > 0.05:
            name = "the young" if young else "the others"
            reasons.append(f"{name} lose {a[m].mean() - b[m].mean():.0%}")
    return reasons

for name, model in (("with the postcode", new), ("wrong for the young", spoiled), ("fair", fair)):
    reasons = gate(model, live, exam)
    print(f"{name:19s} {'BLOCKED: ' + '; '.join(reasons) if reasons else 'RELEASE'}")
```
```text
with the postcode   BLOCKED: address does not matter; more debt, never less risk
wrong for the young BLOCKED: could be 2.9% worse; the young lose 22%
fair                RELEASE
```

The model with the highest accuracy is rejected. The one broken for the young is rejected, with the exact reason. The third passes: it is not the most accurate, but it is the only one you can trust.

Notice the reasons written in plain words: whoever gets "BLOCKED" must know where to start.

### Step 7: are tested and published the same thing?

`bundle` computes a fingerprint for each part and one for the whole.

```python
import hashlib, json

def bundle(**parts):                                       # everything that decides an answer
    prints = {k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()[:8]
              for k, v in parts.items()}
    prints["release"] = hashlib.sha256(json.dumps(prints).encode()).hexdigest()[:8]
    return prints

tested = bundle(code="commit 41c9e02", model="weights v7", threshold=0.5, libraries="sklearn 1.9")
online = bundle(code="commit 41c9e02", model="weights v7", threshold=0.4, libraries="sklearn 1.9")
print("same release:", tested["release"] == online["release"])
print("different:", [k for k in tested if tested[k] != online[k] and k != "release"])
```
```text
same release: False
different: ['threshold']
```

Same code, same model, but someone changed the threshold. The comparison says at once **what** is different. Without it, you would have looked for the problem in the model for hours.

Run it: `python learn.py run 50`.

## In production

### Making it all start by itself

**GitHub Actions** runs commands at every change. You describe it in a file inside the project, `.github/workflows/model.yml`:

```yaml
name: model
on: [pull_request]
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with: {python-version: "3.13", cache: pip}
      - run: pip install -r requirements.txt
      - run: pytest tests/                        # seconds: the code
      - run: python pipeline.py --rows 2000       # minutes: does the whole route work?
      - run: python gate.py --report report.md    # exits with an error if there are reasons to block
  release:
    needs: check
    if: github.ref == 'refs/heads/main'
    environment: production                       # a person must approve
    runs-on: ubuntu-latest
    steps:
      - run: ./deploy.sh
```

Notice two things. `needs: check` starts the release only if the checks passed. `environment: production` can require the approval of a person, to be set up in the project settings. And for the second job to really start, also add `push` on `main` to the events on the `on` line.

The full training often does not live here: it takes too long and needs other machines. The file starts the pipeline elsewhere and waits for the result.

### How the test suite grows

Do not try to imagine everything at once. This works better: **every real failure becomes a test**. Did the model approve an absurd request? That request joins the must-pass cases, forever. After a year you will have the most useful collection there is, because it tells *your* problems.

For behavioural tests involve those who know the trade. Someone from the loans office, in an hour, lists ten rules no programmer would have imagined.

### Day one, three checks

A project without tests does not become safe in a week, and trying often leads to giving up. Start with three: a test on the most used feature, a small training run that gets to the end and the comparison with the model in use. They already stop many of the errors that reach customers. The others you add one failure at a time.

### A card for every model

Together with the version publish a page, the **model card**: what it is for, what it is **not** for, which data it was trained on, the results by group, the known limits, who maintains it. For sensitive uses such as credit, work and health, documentation in Europe can be a legal obligation: talk to whoever handles legal matters.

### How much automation

| Situation | Release |
|---|---|
| Product suggestions, harmless error | Automatic if the gate is green |
| Fraud, prices | Automatic in shadow, then a person approves |
| Credit, health, work | Always a human review, with the reasons in writing |

## Where it breaks

**Tests that compare exact numbers.** `assert accuracy == 0.7314` breaks at every library update. Use a margin: `abs(a - b) < 0.005`, or "not worse than".

**Tests that sometimes pass and sometimes do not.** If nobody trusts them, everyone presses "retry" until it turns green. Fix the seeds, avoid the network and the current time, and do not measure milliseconds on shared machines.

**The gate's exam used for choosing.** If you try twenty models until one passes, you chose on the exam. It is the winner's curse of the lesson on experiments. Change the cases now and then and count the attempts.

**Too many groups that are too small.** With 12 cases a 10-point difference is just chance. Decide a minimum, for example 100, and for those below collect more data.

**The check can be skipped.** "Just this once, it is urgent." If there is a button to bypass it, it will be used at the worst moment. Make sure it leaves a trace with a name.

**You test the file and publish something else.** The model is retrained after the tests "to include the latest data". Nobody checked the one that was published.

## Key terms

| Term | What it means |
|---|---|
| CI (continuous integration) | Testing every change automatically |
| CD (continuous delivery) | Being always ready to release, with few manual steps |
| Unit test | A test on a single function, with a known answer |
| Invariance test | Changing what must not matter and checking that it does not |
| Directional test | Checking that the answer moves the right way |
| Must-pass cases | Examples the model cannot get wrong |
| Quality gate | The set of conditions for being published |
| Segment | A group of customers looked at separately |
| Release bundle | Code, model, thresholds and libraries, with a single fingerprint |
| Model card | The page that describes uses, results and limits of a model |

## Exercise: The gate that blocks worse models

- **`accuracy_drop`** estimates how much worse the new model could be, in the unfavourable case. The two arrays contain 1 where the model was right and 0 where it was wrong, on the same cases. *Hint: work on the case-by-case differences, then average plus `z` standard errors, with `ddof=1`. With a single case the standard error is 0.*
- **`gate`** returns the reasons to block the release; an empty list means "it can be published". It checks four things, in this order: the overall result, each group with at least `min_segment` cases, the response times (the 95th percentile, that is the time 95 requests out of 100 do not exceed) and the must-pass cases. *Hint: do not stop at the first problem. Whoever gets the refusal wants to see them all together.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 50
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A group making up 5% of the customers loses 30 points, the others gain 1. How much does the average change? *Hint: $0.95 \cdot 1 - 0.05 \cdot 30 = -0.55$. Half a point less: easy to miss.*
2. **One more test.** Add to `behaviour` a directional check on income: earning more must not raise the risk. *Hint: `d.assign(income=d["income"] + 0.5)`, and the inequality goes the other way.*
3. **A hidden mistake.** In `debt_ratio` replace `not income > 0` with `income == 0`. Which test finds it? *Hint: try with `nan`. And a negative income? Maybe a test is missing.*
4. **How many cases?** Find the smallest exam with which `fair` meets the 0.02 limit in at least 95 attempts out of 100. *Hint: draw `n` rows at random with `exam.sample(n)` and repeat.*

**Done when** someone proposes a change that improves accuracy but makes a group worse, the check starts by itself, blocks it and explains the reason in one line people understand.

## Check your understanding

**1. Why are code tests not enough for a model?**

- **A.** Because Python does not allow testing models
- **B.** Because the answer also depends on the data and the weights, which change without touching the code
- **C.** Because tests are slow

<details>
<summary>Answer</summary>

**B.** The same code with another month's data produces a different model. That must be checked too.

</details>

**2. The new model has an accuracy one point higher, but changes its answer if the same person changes address. Do you publish it?**

- **A.** Yes, accuracy is what counts
- **B.** Yes, but only at night
- **C.** No: it learnt an unfair shortcut, which accuracy rewards

<details>
<summary>Answer</summary>

**C.** Past data contain past injustices. An invariance test makes them visible.

</details>

**3. With 100 cases the new model turns out 1 point worse; at worst, 2.6. The limit is 2. What do you do?**

- **A.** You use a larger exam, because with 100 cases you cannot know
- **B.** You publish: 1 is less than 2
- **C.** You throw the model away

<details>
<summary>Answer</summary>

**A.** In the lesson, with 4,000 cases, the same model turns out practically level. The exam was too small.

</details>

**4. Total accuracy drops by 2 points. A group making up 10% of the customers loses 22. How do you find out?**

- **A.** By looking harder at the average
- **B.** By computing the metric group by group
- **C.** By waiting for complaints

<details>
<summary>Answer</summary>

**B.** A small group moves the average little, even when the service has become useless for it.

</details>

**5. You tested a version, then someone changes the threshold from 0.5 to 0.4 before the release. Is it the same version?**

- **A.** Yes, the model is the same file
- **B.** Yes, if the change is small
- **C.** No: everything that changes an answer is part of the version

<details>
<summary>Answer</summary>

**C.** With another threshold customers get different decisions. The tests must be run again.

</details>

## Go deeper

- [Google Research: The ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/)
- [Martin Fowler: Continuous Delivery for Machine Learning](https://martinfowler.com/articles/cd4ml.html)
- [GitHub Actions: Building and testing Python](https://docs.github.com/en/actions/tutorials/build-and-test-code/python)

---

[← 49. Docker and CI/CD: releasing without breaking things](../49-docker-cicd/README.md) &nbsp;·&nbsp; [51. Cloud basics: permissions, networks, secrets and costs →](../51-cloud-basics/README.md)
