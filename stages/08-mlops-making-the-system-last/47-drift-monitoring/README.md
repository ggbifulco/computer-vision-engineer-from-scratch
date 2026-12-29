[Computer Vision Engineer from scratch](../../../README.md) / [MLOps: making the system last](../README.md)

# Drift: noticing that the world has changed

A model does not break: it gets old. Customers change, prices rise, fraudsters learn. You build a system that notices in time, without waking you up every night for nothing.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/47-drift-monitoring/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/drift-monitoring)

## Why you need it

March 2020. With the lockdown, shopping, travel and schedules change overnight. Many models that predicted sales start getting things wrong within days. Nobody touched the code. People changed.

Usually it happens more slowly. The customers of an app are a bit older than a year ago. Prices rise. A new type of fraud replaces the old one. The model keeps answering, as sure as on the first day, on the basis of a world that no longer exists. This is called **drift**.

The difficulty is that often you cannot measure the errors. To know whether a loan will go badly you have to wait months. You must notice the problem **before** knowing the right answers.

In this lesson you will learn:

- the three types of drift, and why one is harmless more often than the others;
- to measure how far a distribution has moved;
- to build alarms people do not learn to ignore;
- to estimate accuracy without the answers;
- what to do when the alarm rings.

## How it works

### Three ways of changing

Let us call $x$ the input data (the customer) and $y$ the answer (is it a fraud or not).

![Four worlds seen by the same model](figures/kinds.en.svg)

*The dashed line is the rule the model learnt. Red dots: frauds. The model works if the red ones are to the right of the line.*

- **Data drift**: $P(x)$ changes, that is **who** arrives. Customers are older, but for the same customer the answer is the same. The rule still holds. It can be harmless, or take the model into areas it knows little about.
- **Label drift**: $P(y)$ changes, that is **how often** it happens. More frauds in general. The order of the risks stays good, but the probabilities are too low.
- **Concept drift**: $P(y \mid x)$ changes, that is **the rule**. The same customer, with the same data, behaves differently today. It is the most dangerous.

$P(y \mid x)$ reads "probability of $y$ knowing $x$": you met it in the lesson on probability.

### How far a feature has moved

You need a number that compares two distributions. The most used in companies is the **PSI** (population stability index). Split the training values into ten ranges each holding 10% of the data, and look at how many of today's values fall into each.

![The same feature in training and today](figures/psi.en.svg)

*If the blue and yellow bars had the same height, the PSI would be zero.*

For each range $i$, with $p_i$ the share in training and $q_i$ today's:

$$
\text{PSI} = \sum_i (q_i - p_i) \, \ln \frac{q_i}{p_i}
$$

An example with a single range: in training it holds 10% of the data, today 20%. Its contribution is $(0.2 - 0.1) \cdot \ln 2 \approx 0.07$. The two factors always have the same sign, so every difference **adds** and nothing cancels out.

| PSI | Usual reading |
|---|---|
| Below 0.1 | Almost the same |
| Between 0.1 and 0.25 | Worth a look |
| Above 0.25 | Strong change |

These are conventions, not laws. With few data per day the PSI rises even by pure chance, as you will see.

### An alarm someone listens to

With 50 features checked every day, some will cross the threshold by chance. After two weeks of false alarms nobody looks at the notifications any more, and it is like not having them. Two filters help:

- a threshold on the **size** of the change, not on the p-value;
- **persistence**: you warn only if it lasts several days.

![A one-off and a lasting change](figures/monitor.en.svg)

*Day 9 was a holiday. From day 22 something really changed.*

### When single features are not enough

Age and income can each have the same distribution as before, but combine differently.

![Two features equal on their own, different together](figures/pair.en.svg)

*Looking at one axis at a time you would notice nothing.*

The idea to find out is a nice one: you train a second model to answer the question **"is this row old or new?"**. If it cannot (AUC around 0.5), the two periods are indistinguishable. If it can, something changed, and the features it uses say what. It is called a **domain classifier**.

### Estimating accuracy without the answers

If a well calibrated model says "80%", it is right about 8 times out of 10. So its expected accuracy can be computed from the probabilities alone:

$$
\widehat{\text{accuracy}} = \frac{1}{n} \sum_{i=1}^{n} \max(p_i, \; 1 - p_i)
$$

For each case you take the probability of the chosen answer, then the average. It works if the customers change. It does **not** work if the rules change, because then the probabilities themselves are wrong.

![Estimated and real accuracy](figures/expected.en.svg)

*In the first two situations the estimate is good. In the others the model is too optimistic about itself.*

## Build it

### Step 1: four worlds

A data factory with three knobs: `age` moves the customers, `risk` raises the frauds, `sign` reverses the rule. Age is standardised: 0 is the previous average. The model is trained only once, in the first world.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
rng = np.random.default_rng(0)

def world(n, age=0.0, risk=0.0, sign=1):                   # two features and one answer
    X = rng.normal([age, 0], 1, (n, 2))
    p = 1 / (1 + np.exp(-(1.5 * sign * X[:, 0] + X[:, 1] + risk)))
    return X, (rng.random(n) < p).astype(int)

X, y = world(8000)
model = HistGradientBoostingClassifier(max_iter=60, random_state=0).fit(X, y)
worlds = {"same as before": {}, "older customers": {"age": 1.5}, "more frauds": {"risk": 1.5},
          "rules reversed": {"sign": -1}}
for name, change in worlds.items():
    Xn, yn = world(4000, **change)
    print(f"{name:15s} age {Xn[:, 0].mean():+.1f}   frauds {yn.mean():.0%}   "
          f"accuracy {model.score(Xn, yn):.0%}")
```
```text
same as before  age -0.0   frauds 50%   accuracy 75%
older customers age +1.5   frauds 82%   accuracy 85%
more frauds     age -0.0   frauds 73%   accuracy 69%
rules reversed  age +0.0   frauds 49%   accuracy 42%
```

- **Older customers**: the data are very different, yet accuracy **rises** to 85%. The new customers are easier cases. An alarm on the data would have rung for good news.
- **More frauds**: it drops to 69%, because the model underestimates the risk.
- **Rules reversed**: 42%, worse than flipping a coin. And look at the first column: the average age is **identical** to before. No check on the input data would find it.

### Step 2: the PSI

`np.quantile` finds the borders of the ten ranges on the training data. `np.clip(..., 1e-4, None)` avoids the logarithm of zero when a range is empty.

```python
def shares(values, edges):                                 # how many values fall into each bin
    return np.histogram(values, np.r_[-np.inf, edges, np.inf])[0] / len(values)

def psi(reference, new, bins=10):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1])
    p, q = (np.clip(shares(v, edges), 1e-4, None) for v in (reference, new))
    return ((q - p) * np.log(q / p)).sum()

reference = rng.normal(0, 1, 20_000)
quarters = np.quantile(reference, [0.25, 0.5, 0.75])
print("shares:", shares(rng.normal(0.5, 1, 20_000), quarters).round(2))
for shift in (0, 0.1, 0.3, 0.5, 1.0):
    print(f"moved by {shift:.1f}: PSI {psi(reference, rng.normal(shift, 1, 20_000)):.3f}")
```
```text
shares: [0.12 0.19 0.26 0.43]
moved by 0.0: PSI 0.001
moved by 0.1: PSI 0.011
moved by 0.3: PSI 0.085
moved by 0.5: PSI 0.251
moved by 1.0: PSI 0.933
```

The first line shows the idea with four ranges: in training they held 25% each, after the shift they become 12, 19, 26 and 43%. Further down, the PSI grows with the shift: with 0.3 standard deviations it is 0.085, with 0.5 it exceeds 0.25.

### Step 3: the p-value trap

A tiny shift, 0.03 standard deviations, always the same. Only the number of rows changes. `ks_2samp` is a classic test, the **Kolmogorov-Smirnov** test: it measures the largest distance (`gap`) between the two cumulative distributions.

```python
from scipy.stats import ks_2samp

print("   rows   p-value    gap    PSI")
for n in (500, 5000, 200_000):                             # the same tiny change, 0.03
    a, b = rng.normal(0, 1, n), rng.normal(0.03, 1, n)
    test = ks_2samp(a, b)
    print(f"{n:7d}   {test.pvalue:.0e}  {test.statistic:.3f}  {psi(a, b):.3f}")
```
```text
   rows   p-value    gap    PSI
    500   1e-01  0.076  0.057
   5000   3e-02  0.029  0.006
 200000   1e-18  0.015  0.001
```

The p-value goes from 0.1 to 0.000000000000000001. The world has not changed more: we just counted more rows. PSI and distance, instead, tell the truth: with many data they **drop**, because the noise disappears and an insignificant change remains.

With 500 rows, on the other hand, the PSI is 0.057 almost entirely because of chance. Keep it in mind for the next step.

### Step 4: false alarms

Two months in which **nothing changes**: 50 features, 300 customers a day. We count the alarms with four different rules.

```python
days, features = 60, 50                                    # nothing changes for two months
quiet = np.array([[psi(reference[:2000], rng.normal(0, 1, 300)) for _ in range(features)]
                  for _ in range(days)])
print(f"PSI of features that did not change: {quiet.mean():.3f}, highest {quiet.max():.3f}")

def alarms(values, limit, in_a_row):                       # one alarm when the streak is complete
    streak, total = np.zeros(values.shape[1], int), 0
    for day in values:
        streak = np.where(day > limit, streak + 1, 0)
        total += (streak == in_a_row).sum()
    return total

for limit, in_a_row in ((0.05, 1), (0.05, 3), (0.1, 1), (0.1, 3)):
    print(f"limit {limit}, {in_a_row} days in a row: {alarms(quiet, limit, in_a_row)} false alarms")
```
```text
PSI of features that did not change: 0.033, highest 0.117
limit 0.05, 1 days in a row: 350 false alarms
limit 0.05, 3 days in a row: 4 false alarms
limit 0.1, 1 days in a row: 4 false alarms
limit 0.1, 3 days in a row: 0 false alarms
```

With threshold 0.05 and a single day you get 350 alarms, almost six a day, all false. Asking for three days in a row they drop to 4. With threshold 0.1 and three days, zero.

The method matters more than the numbers: **take a quiet period from the past, try the rules and choose the one that would have kept silent**. Thresholds copied from an article do not know your data.

### Step 5: old or new?

Two closely linked features. In the second case the link is reversed, but each one, on its own, stays the same.

```python
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

def pair(n, link):                                         # two features that move together
    a = rng.normal(size=n)
    return np.c_[a, link * a + np.sqrt(1 - link ** 2) * rng.normal(size=n)]

def can_tell(old, new):                                    # a model that guesses "old or new?"
    X, y = np.vstack([old, new]), np.r_[np.zeros(len(old)), np.ones(len(new))]
    guess = HistGradientBoostingClassifier(max_iter=50, random_state=0)
    p = cross_val_predict(guess, X, y, cv=3, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)

old = pair(3000, 0.9)
for name, new in {"nothing changed": pair(3000, 0.9), "link reversed": pair(3000, -0.9)}.items():
    print(f"{name:15s} PSI {psi(old[:, 0], new[:, 0]):.2f} and {psi(old[:, 1], new[:, 1]):.2f}, "
          f"old or new? AUC {can_tell(old, new):.2f}")
```
```text
nothing changed PSI 0.00 and 0.01, old or new? AUC 0.49
link reversed   PSI 0.00 and 0.01, old or new? AUC 0.94
```

PSI zero in both cases. The domain classifier instead goes from 0.49 (guessing) to **0.94**: it tells old from new very well. `cross_val_predict` makes sure each row is judged by a model that has never seen it, otherwise it would look good only for having memorised them.

### Step 6: the estimated accuracy

A logistic regression, whose probabilities are reliable here. "Expected" is computed without looking at the answers.

```python
from sklearn.linear_model import LogisticRegression

calm = LogisticRegression().fit(X, y)                      # its probabilities are reliable
print("                 expected   real")
for name, change in worlds.items():
    Xn, yn = world(4000, **change)
    p = calm.predict_proba(Xn)[:, 1]
    expected = np.maximum(p, 1 - p).mean()                 # no answers needed
    print(f"{name:15s}  {expected:7.0%}  {calm.score(Xn, yn):6.0%}")
```
```text
                 expected   real
same as before       77%     75%
older customers      85%     86%
more frauds          77%     70%
rules reversed       77%     42%
```

With older customers the estimate is almost perfect: 85% against 86%. With more frauds it is optimistic, 77 against 70. With the rules reversed it is **completely blind**: 77% declared, 42% real.

Practical conclusion: you always need a small stream of true answers. Even just 100 cases a week, checked by a person.

### Step 7: retraining, but on what?

The rules changed a month ago. We have 8,000 old cases and the new ones collected since.

```python
Xt, yt = world(4000, sign=-1)                              # the rules changed a month ago
for name, (Xs, ys) in {"no retraining": (X, y), "only the last 300": world(300, sign=-1),
                       "only the last 3000": world(3000, sign=-1)}.items():
    m = LogisticRegression().fit(Xs, ys)
    print(f"{name:20s} accuracy {m.score(Xt, yt):.0%}")
new = world(300, sign=-1)
m = LogisticRegression().fit(np.vstack([X, new[0]]), np.r_[y, new[1]])
print(f"{'all, old and new':20s} accuracy {m.score(Xt, yt):.0%}")
```
```text
no retraining        accuracy 42%
only the last 300    accuracy 76%
only the last 3000   accuracy 76%
all, old and new     accuracy 42%
```

Three hundred new cases are enough to get back to 76%. Adding them to the 8,000 old ones is **useless**: they stay a minority, and the model keeps believing the past. "More data is better" holds only if they describe the same world.

It is an extreme case, because here the rule was reversed completely. When the change is partial, old data still help: usually you give more weight to recent ones and compare the two approaches on the last few days.

Run it: `python learn.py run 47`.

## In production

### What to look at, and when you know it

![How long each measure takes](figures/delay.en.svg)

*The most useful measures are the slowest. The fastest only say that something changed.*

| Level | Examples | Who acts |
|---|---|---|
| Service | Errors, response times | Whoever runs the systems, at once |
| Data | Missing values, new categories, PSI | Whoever looks after the data, the same day |
| Answers | Average probability, share of "yes" | Whoever looks after the model, the same day |
| Results | Real accuracy, money saved | The whole team, every week |

The distribution of the **answers** is the first chart to build: it is a single number, available at once, and reacts to almost all problems. If the model used to block 2% of the payments and today blocks 8%, whatever the cause: someone must look.

### The alarm rings. Now what?

Before retraining, in this order:

1. **Is it a fault?** Most sudden drifts are broken data: a renamed field, a changed unit, an updated app. Check the date of the last release.
2. **Is it seasonal?** December resembles last December, not November. Compare with the same period of the year before.
3. **Does it do damage?** Measure accuracy on a recent sample with true answers. If it holds, take note and move on.
4. **Only now, retrain**: on recent data, and publish the new model only if it beats the one in use on an exam of fresh data (this is the **quality gate**).
5. **If you cannot wait**, go back to a simple rule or let people decide the doubtful cases.

Retraining automatically at every alarm is dangerous: if the data are broken, you train a model on rubbish.

### The model changes the world it observes

If the model blocks a payment, you will never know whether it was really a fraud. The next month the data contain only what the model let through, and the new model learns from the choices of the old one. It is a **feedback loop**. The remedy is letting a small random share through, for example 0.5% of the low-amount cases, and using it to measure.

### Tools

**Evidently** computes these statistics and produces ready-made pages: a good start when there are many features. SageMaker and Vertex AI offer similar checks for the models they host. The basic calculation, though, is the ten lines you wrote: start with those, on three features and on the answers.

## Where it breaks

**The reference is wrong.** You compare today with the training data of two years ago: everything looks changed, always. Use a recent period when the model worked well.

**Alarms on every feature in the same way.** A feature the model hardly uses can change as much as it likes. Focus on the ten most important.

**An average that hides a group.** Total accuracy holds, but for the customers of one country it collapsed. Check the main groups one by one.

**A category never seen.** "Payment by watch" arrives. The model treats it as unknown and the PSI, built on the old categories, does not notice. Count how often new values appear.

**You do not save the requests.** When the doubt comes you would like to compare today's data with those of three months ago, but they do not exist. Start logging from day one.

**You mistake skew for drift.** If the problem has been there since release day, the world has nothing to do with it: the features are computed one way for training and another in production. It is called **training-serving skew**, and is fixed in the code.

## Key terms

| Term | What it means |
|---|---|
| Drift | A change over time in the data or in the rules |
| Data drift | Who arrives changes, not the rule |
| Label drift | How often the thing to predict happens changes |
| Concept drift | The rule changes: same data, different answer |
| PSI | A number that says how different two distributions are |
| Kolmogorov-Smirnov test | A test based on the largest distance between two distributions |
| Domain classifier | A model that tries to tell old and new data apart |
| Expected accuracy | Accuracy estimated from the probabilities, without answers |
| Feedback loop | The model influences the data it will be retrained with |
| Reference period | The "normal" data today's are compared with |

## Exercise: An alarm nobody learns to ignore

- **`ks`** measures how different two groups of values are with the Kolmogorov-Smirnov statistic. For each value ask yourself: what share of the first group lies below it? And of the second? The statistic is the largest difference you find. *Hint: sort the two groups and use `np.searchsorted(..., side="right")` divided by the length.*
- **`ks_threshold`** says beyond which difference chance is no longer enough as an explanation. If you check 200 features, you must be 200 times stricter with each: it is the Bonferroni correction. *Hint: the formula is written in the code; `alpha` must be divided by `tests`.*
- **`Monitor.check`** receives today's data and returns the features to raise the alarm for. The shift must exceed both the statistical threshold and `min_gap`, and last `days` checks in a row. The alarm rings **only once** per episode, a quiet day resets the count and an absent feature leaves it as it is. *Hint: warn when the count equals `days`, not when it exceeds it.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 47
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Three ranges: in training 50%, 30% and 20%, today 40%, 30% and 30%. Compute the PSI. *Hint: $-0.1 \cdot \ln 0.8 \approx 0.022$, then 0, then $0.1 \cdot \ln 1.5 \approx 0.041$. In all 0.063.*
2. **Categories.** Write a version of `psi` for a feature with values such as "card", "transfer", "cash". What do you do with a value never seen? *Hint: one range per category, plus one called "other".*
3. **A late alarm.** In step 4 add a shift of 0.3 to one feature from day 30. After how many days does each of the four rules ring? *Hint: fewer false alarms also means noticing later.*
4. **Old data with a weight.** In step 7 train on everything, but with `sample_weight` 1 for the new and 0.02 for the old. *Hint: `np.r_[np.full(len(X), 0.02), np.ones(300)]`.*

**Done when** you have a daily check on three features and on the answers that keeps silent for a month of quiet data and rings within three days when a friend secretly changes the data.

## Check your understanding

**1. Customers are on average older than those in training. Has the model become worse?**

- **A.** Yes, always
- **B.** No, never
- **C.** Not necessarily: you have to measure it. In the lesson accuracy even rises

<details>
<summary>Answer</summary>

**C.** Different data do not mean more errors. What matters is whether the learnt rule still holds for today's customers.

</details>

**2. With 200,000 rows a day, a statistical test finds a change with a tiny p-value. What do you check?**

- **A.** How large the change is
- **B.** Nothing, it is an emergency
- **C.** Whether the computer works

<details>
<summary>Answer</summary>

**A.** With a great many data any trifle becomes significant. The p-value says whether it is there, not whether it matters.

</details>

**3. Why wait for three days in a row above the threshold before warning?**

- **A.** To save energy
- **B.** Because one strange day often happens by chance, three in a row almost never
- **C.** Because the data arrive every three days

<details>
<summary>Answer</summary>

**B.** In the lesson false alarms drop from 350 to 4. A system that always shouts gets ignored.

</details>

**4. Every feature, on its own, is the same as before. Can there be drift?**

- **A.** No, by definition
- **B.** Yes, the way they combine may have changed
- **C.** Only if there are few data

<details>
<summary>Answer</summary>

**B.** A model that tries to tell old and new data apart finds it: in the lesson it reaches an AUC of 0.94.

</details>

**5. Which drift can you not see by looking only at the input data?**

- **A.** That of ages
- **B.** That of missing values
- **C.** That of the rules: same customers, but different behaviour

<details>
<summary>Answer</summary>

**C.** It is concept drift. To find it you need the true answers, even just on a small sample.

</details>

## Go deeper

- [Evidently: Quickstart ML](https://docs.evidentlyai.com/quickstart_ml)
- [scikit-learn: Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [Google: Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)

---

[← 46. Cloud basics: permissions, networks, secrets and costs](../46-cloud-basics/README.md) &nbsp;·&nbsp; [48. MLOps: keeping a model alive for years →](../48-mlops/README.md)
