[Computer Vision Engineer from scratch](../../../README.md) / [Classifying images](../README.md)

# Splitting data and avoiding leakage

A model can score 100% in your tests and fail on its first day at work. You learn to split data honestly and to track down information that should not have been there.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/21-data-splits-leakage/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/data-splits-leakage)

## Why you need it

A student gets full marks in an exam. Brilliant. Then you find out they had seen the questions the day before. That mark no longer says anything about what they know.

With models it happens all the time, and hardly ever in bad faith. You test the model, get a splendid result, present it, put it into production. Two weeks later someone calls you: it is wrong half of the time. What happened? The exam contained information that is not there in the real job. It is called **data leakage**.

It is the most expensive mistake in this trade, because it looks like a success. You find out about a terrible model at once, about a "perfect" one much later.

In this lesson we will use a trick: data in which **there is nothing to learn**, because the answer is a coin toss. No honest model can go above 50%. Every time you see a higher number you will know the method is cheating. You will learn:

- what training, validation and test sets are for;
- how to choose the split: by person, over time, in proportion;
- to use **cross-validation**, when data are few;
- to recognise the most common ways information passes from one side to the other.

## How it works

### Why an exam is needed

A model can learn in two ways: by understanding the rule or by memorising the examples. On examples already seen the two ways give the same result, an excellent one. The difference only shows on **new** examples.

That is why you set aside a slice of data the model does not see during training. That score estimates how well it will do tomorrow, on real cases.

### Three groups, not two

If you try ten models and keep the one that does best on the exam, you are using the exam to **choose**. So you need a third group:

![The three groups of data and their jobs](figures/three-sets.en.svg)

*The proportions are a guide: with millions of examples a few percent is enough for validation and test.*

- **Training set**: the examples the model learns from.
- **Validation set**: the examples on which you compare the alternatives: which model, which features, which threshold.
- **Test set**: the final exam. You use it once, when everything is already decided.

Why be so strict about "once"? Because picking the best also rewards luck. Imagine 500 people tossing a coin to answer 200 questions. On average they guess half of them, but the luckiest gets around 60%. They know nothing: they are just the best of many.

![The best score grows with the number of attempts](figures/luck.en.svg)

*All these models answer at random. The more you try, the better the best one looks.*

There is also a handy formula for how much a score can swing. If the true accuracy is $p$ and the test has $n$ examples, the typical swing is:

$$
\text{standard error} = \sqrt{\frac{p\,(1-p)}{n}}
$$

With $p = 0.5$ and $n = 200$ it is $\sqrt{0.25/200} \approx 0.035$, that is 3.5 points. So a model at 85% and one at 87% on 200 examples may be equally good.

### The question to start from

How do you split the data? There is no single answer, but there is a question that always works: **what will be new when the model does the real job?** The exam must be new in the same way.

| What will be new | How you split |
|---|---|
| Only the example, similar to the others | At random |
| The person, the shop, the machine | By **group**: each group stays entirely on one side |
| The moment | By **time**: training first, test later |
| A class is rare | At random, but **stratified**: each part has the same percentage of rare cases |

### Splitting by group

You have 600 X-rays of 60 patients, ten each. If you shuffle them at random, almost every patient ends up on both sides. The model can learn that *that* chest belongs to an ill person, without understanding anything about the illness.

![Split by scan and by patient](figures/patients.en.svg)

*Each row is a patient, each square a scan. On the right patients P3 and P7 are completely unknown to the model.*

### Splitting over time

With data that change day after day there is a similar problem. If the test set is made of days picked at random, each one sits next to the day before and the day after, already seen. Copying the neighbour is enough. But when the model does the real job, the "day after" will not exist yet.

![Random days and last days](figures/time.en.svg)

*At the top, the test days are surrounded by known days. At the bottom, the model really has to look ahead.*

### Cross-validation: when data are few

With 300 examples, setting 60 aside creates two problems: you learn from fewer data and you measure on very few. **Cross-validation** solves both. Split the data into 5 parts, called *folds*. In turn, each part is the exam and the other four are the training set. At the end you take the average:

$$
\text{score} = \frac{1}{k}\sum_{i=1}^{k} s_i
$$

where $k$ is the number of parts and $s_i$ the score of round $i$.

![The five rounds of cross-validation](figures/folds.en.svg)

*In the end each example has been used once as an exam and four times to learn.*

Cross-validation takes the place of the validation set, not of the test set: here too you pick the best, so here too luck counts.

### The three most common leaks

**1. The data preparation has seen the exam.** You compute the mean of a column, choose the best features or fill in missing values using *all* the data, and only then split. Those computations already contain information about the test set. The rule: split first, then learn anything, averages and choices included.

**2. Duplicates.** The same photo cropped, the same listing posted again, the same customer with two codes. If one copy is in the training set and one in the test set, the exam contains a question already seen.

**3. Information from the future.** This is the sneakiest. A column exists in today's table, but at the moment you should have made the prediction it was empty.

![Valid information and information that arrives later](figures/timeline.en.svg)

*To predict who will leave you can use complaints. Not the closing form: whoever filled it in has already left.*

## Build it

### Step 1: memorising

Our model is the simplest possible: for each new example it looks for the most similar one it knows and copies its answer. It is called **nearest neighbour**. The line with `[:, None]` compares each example with all the others in one go, thanks to broadcasting.

The answers in `y` are coin tosses: there is nothing to understand.

```python
import numpy as np
rng = np.random.default_rng(0)

def nearest(Xtr, ytr, X):                                  # copy the most similar example
    d = ((X[:, None] - Xtr[None]) ** 2).sum(-1)
    return ytr[d.argmin(1)]

X = rng.normal(size=(400, 10))
y = rng.integers(0, 2, 400)                                # a coin flip: there is nothing to learn
tr, te = slice(0, 300), slice(300, 400)
print(f"right answers on known data {(nearest(X[tr], y[tr], X[tr]) == y[tr]).mean():.0%}")
print(f"right answers on new data   {(nearest(X[tr], y[tr], X[te]) == y[te]).mean():.0%}")
```
```text
right answers on known data 100%
right answers on new data   47%
```

On known data it is perfect: the example most similar to an example is the example itself. On new data it is worth as much as a coin. If you had only looked at the first line you would have thought of a masterpiece.

### Step 2: the luckiest of 500

Now there are 500 "models" and they all answer at random. We keep the best on the validation set and try it again on the test set, where of course it answers at random once more.

```python
validation, test = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
guesses = rng.integers(0, 2, (500, 200))                   # 500 "models" that answer at random
on_validation = (guesses == validation).mean(1)
winner = on_validation.argmax()
print(f"the best of 500 on validation: {on_validation[winner]:.1%}")
print(f"the same model on the test:    {(rng.integers(0, 2, 200) == test).mean():.1%}")
```
```text
the best of 500 on validation: 60.5%
the same model on the test:    46.5%
```

Above 60% on the validation set, below 50% on the test set. That is why the score of the chosen model must always be measured again, on data that took no part in the choice.

### Step 3: recognising the person instead of the illness

Each patient has a "body" made of 20 numbers, and each scan is that body plus a little noise. The illness is again a coin, tossed once per patient. We repeat the test 50 times and take the average.

```python
people = np.repeat(np.arange(60), 10)                      # 60 patients, 10 scans each
body = rng.normal(size=(60, 20))                           # every patient has a recognisable body
scans = body[people] + 0.3 * rng.normal(size=(600, 20))

by_scan, by_patient = [], []
for _ in range(50):
    illness = rng.integers(0, 2, 60)[people]               # again a coin flip, one per patient
    new_scans = rng.random(600) < 0.25
    new_people = np.isin(people, rng.choice(60, 15, replace=False))
    for new, scores in ((new_scans, by_scan), (new_people, by_patient)):
        guess = nearest(scans[~new], illness[~new], scans[new])
        scores.append((guess == illness[new]).mean())
print(f"split by scan:    {np.mean(by_scan):.0%}")
print(f"split by patient: {np.mean(by_patient):.0%}")
```
```text
split by scan:    100%
split by patient: 51%
```

With the split by scan the model scores **100%** on an impossible problem. It finds another X-ray of the same patient and copies the diagnosis. With the split by patient we are back to the truth: 51%, that is nothing.

This mistake is found in published scientific papers too. The typical sign is a sentence like "we split the images at random", when there are fewer people than images.

### Step 4: random days or future days

A demand that goes up and down in random steps, a little every day. The model forecasts by copying the closest known day. The error is the average distance between forecast and reality.

```python
days = np.arange(600)
demand = np.cumsum(rng.normal(size=600))                   # it wanders, a little every day

def error(train, test):                                    # predict with the closest known day
    closest = np.abs(days[test][:, None] - days[train][None]).argmin(1)
    return np.abs(demand[test] - demand[train][closest]).mean()

shuffled = rng.permutation(600)
print(f"random days:         average error {error(shuffled[:480], shuffled[480:]):.2f}")
print(f"the last 120 days:   average error {error(days[:480], days[480:]):.2f}")
```
```text
random days:         average error 0.76
the last 120 days:   average error 8.91
```

The same model, the same data: with the wrong split the error looks **almost 12 times** smaller. If your job is to forecast the future, only the second line is the truth.

### Step 5: choosing the columns while looking at the answers

Eighty examples and 3,000 columns of pure noise. `pick` keeps the 20 columns that look most like the answer. Among 3,000 random columns some are bound to look like it, by chance.

`cross_validate` runs cross-validation in eight rounds. The only difference is **when** the columns are chosen: once on all the data, or in each round, using only the training part.

```python
def pick(X, y, k=20):                                      # the k columns most linked to the answer
    return np.abs((X - X.mean(0)).T @ (y - y.mean())).argsort()[-k:]

def cross_validate(X, y, choose_inside, folds=8):
    parts, all_data = np.array_split(rng.permutation(len(y)), folds), pick(X, y)
    scores = []
    for part in parts:                                     # each part is the exam once
        rest = np.setdiff1d(np.arange(len(y)), part)
        cols = pick(X[rest], y[rest]) if choose_inside else all_data
        guess = nearest(X[np.ix_(rest, cols)], y[rest], X[np.ix_(part, cols)])
        scores.append((guess == y[part]).mean())
    return np.mean(scores)

for name, inside in {"chosen on all the data": False, "chosen in each round  ": True}.items():
    scores = [cross_validate(rng.normal(size=(80, 3000)), rng.integers(0, 2, 80), inside)
              for _ in range(20)]
    print(f"columns {name}: {np.mean(scores):.0%}")
```
```text
columns chosen on all the data: 79%
columns chosen in each round  : 50%
```

79% against 50%, and the truth is 50%. The cross-validation was written correctly, but the choice of columns had already read the answers of every part. A choice made by looking at the data is **training**, even if you never called `fit`.

### Step 6: how much a score swings

At last some data in which there is something to learn. We repeat the experiment 200 times, each time with 300 new examples. We compare a single split with five rounds of cross-validation.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

single, five = [], []
for _ in range(200):
    X = rng.normal(size=(300, 5))
    y = (X[:, 0] + rng.normal(size=300) > 0).astype(int)   # now there is something to learn
    single.append(LogisticRegression().fit(X[60:], y[60:]).score(X[:60], y[:60]))
    five.append(cross_val_score(LogisticRegression(), X, y, cv=5).mean())
print(f"one split:  average {np.mean(single):.3f}, typical swing {np.std(single):.3f}")
print(f"five folds: average {np.mean(five):.3f}, typical swing {np.std(five):.3f}")
```
```text
one split:  average 0.745, typical swing 0.056
five folds: average 0.744, typical swing 0.028
```

The average is the same, about 74%, but with a single split the result swings twice as much: 5.6 points against 2.8. The formula had warned us: with 60 examples it gives $\sqrt{0.74 \cdot 0.26 / 60} \approx 0.056$.

### Step 7: a one-minute check

For each column we measure how well, **on its own**, it tells who left from who stayed. `separation` compares all the pairs: 0.5 means the column is useless, 1 that it separates perfectly. It is the ROC AUC, which we will study in the next lesson.

```python
n = 1000
left = (rng.random(n) < 0.2).astype(int)                   # did the customer leave?
table = {"months as a customer": rng.normal(24, 8, n) - 6 * left,
         "complaints": rng.poisson(1 + 1.2 * left),
         "days since closing form": np.where(left == 1, rng.integers(1, 30, n), 0),
         "favourite colour": rng.integers(0, 5, n)}

def separation(x, y):                                      # 0.5: useless alone, 1: perfect alone
    pairs = x[y == 1][:, None] - x[y == 0][None]
    auc = (pairs > 0).mean() + (pairs == 0).mean() / 2
    return max(auc, 1 - auc)

for name, column in table.items():
    s = separation(column, left)
    print(f"{name:24s} {s:.2f}" + ("   <- too good, ask when it is written" if s > 0.95 else ""))
```
```text
months as a customer     0.72
complaints               0.79
days since closing form  1.00   <- too good, ask when it is written
favourite colour         0.51
```

Complaints reach 0.79: useful and believable. Days since the closing form reach 1.00. No human behaviour is that predictable. When you see such a number, the question is: *at what moment does someone write this value?*

Run it: `python learn.py run 21`.

## In production

### With scikit-learn

The splits in the table already exist. The **pipeline** joins preparation and model into a single object: in each round it is retrained as a whole, so averages and choices never see the exam.

```python
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), SelectKBest(k=20), LogisticRegression())

cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))  # rare class
cross_val_score(model, X, y, cv=GroupKFold(5), groups=patient_id)                  # new people
cross_val_score(model, X, y, cv=TimeSeriesSplit(5, gap=7))                         # the future
```

`gap=7` leaves an empty week between training and test. It is needed when the answer becomes known late: if today you want to know who will not pay within 7 days, for the last 7 days you do not know the outcome yet.

### A group can hide

Groups are not always people. Ask yourself what the examples have in common:

- photos taken in the same session, with the same light;
- messages of the same conversation;
- products of the same batch, measurements of the same sensor;
- pages of the same site, articles of the same agency.

If new sessions, batches or sites will arrive in the real job, the exam must have them too.

### With photos and videos

Images deceive more than tables, because two different files can be almost the same photo:

- **neighbouring frames** of a video are almost identical. Split by video, never by frame;
- **ten photos of the same part**, slightly turned, all go on the same side;
- **copies made with data augmentation** are created after the split, and only in the training set;
- the **background** can give the answer away. If all the photos of broken parts come from the same table, the model learns the table.

To find near duplicates have an already trained network describe each photo, turning it into a list of numbers (**embedding**), and check the most similar pairs between training and test. Looking at about fifty is enough to see whether there is a problem.

### The feature sheet

For each column write three things: where it comes from, **when** it becomes available, who updates it. It is boring work, an hour's worth, and it is the best leakage detector there is. Beware of columns that are corrected later: the value you read today may differ from the one that was there that day.

### Save the split

Along with the model, keep the list of identifiers of each group of data. If in three months you want to compare a new model with the old one, they must sit the same exam. A simple, stable method is to decide the side with a hash function on the identifier: the same customer always lands on the same side, even when new data arrive.

### The test set wears out

Each time you look at the result on the test set and then change something, the test becomes a bit more of a validation set. Keep a record of how many times you used it. After a few dozen looks it is worth collecting a new one.

## Where it breaks

**You standardise before splitting.** Mean and standard deviation computed on everything contain the test set too. With many data the effect is tiny, with few it is not. The pipeline solves the problem without a thought.

**You copy the rare cases before splitting.** If you duplicate rare examples and then shuffle, the same row is in training and test. Split first, then copy only in the training set.

**You remove identical duplicates and stop there.** A resized photo or a text with one extra comma are not identical, but to the model they are. Look for similarity: with embeddings it is easy.

**You mistake "the model is good" for "the exam is easy".** If every model you try goes above 95%, even the simplest, look at the exam before the models.

**You use random cross-validation on data over time.** Most functions shuffle without asking. For time use `TimeSeriesSplit` or walk-forward validation: you train up to a certain day, test on the days after, move the day forward and repeat.

**You find one leak and fix only that one.** They usually do not travel alone. After the fix, run the check of step 7 again from the start.

## Key terms

| Term | What it means |
|---|---|
| Training set | The examples the model learns from |
| Validation set | The examples on which model, features and threshold are chosen |
| Test set | The final exam, to be used once |
| Data leakage | Information in the exam that would not be there in the real job |
| Cross-validation | Letting each part of the data be the exam in turn |
| Fold | One of the parts of cross-validation |
| Split by group | All the examples of the same person stay on one side |
| Stratified split | Each part has the same percentage of each class |
| Standard error | How much a measure usually swings if you repeat it on other data |
| Nearest neighbour | The model that copies the answer of the most similar example |
| Pipeline | Preparation and model joined into a single object |
| Hash | A function that turns a text into a number, always the same one |

## Exercise: Splitting by group and over time

Two honest splits to write by hand.

- **`group_folds`** gives each row a part number, from 0 to `k - 1`. All the rows of a group, for example a patient, must end up in the same part, and the parts must have about the same number of rows. The method is the one for loading vans: take the groups from the largest to the smallest and put each in the emptiest part. *Hint: `np.unique` with `return_inverse` and `return_counts` gives you almost everything.*
- **`time_folds`** creates test windows one after another, always in the future. There is a real complication: a row's answer is known only after `horizon` days, like a loan whose outcome you learn when it is due. In the training set you may only put rows whose answer was already known at the start of the window. *Hint: the condition is `times + horizon <= start`.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 21
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A model has an accuracy of 80% on 100 examples. What is the standard error? And on 10,000? *Hint: $0.8 \cdot 0.2 = 0.16$.*
2. **More attempts.** In step 2 try 10, 100 and 10,000 random models. How does the score of the best one grow? And if the validation set had 2,000 questions instead of 200? *Hint: only change the sizes of `guesses` and `validation`.*
3. **A less recognisable patient.** In step 3 raise the noise from 0.3 to 1, 2 and 4. When does the advantage of the wrong split disappear? *Hint: the more noise there is, the less two scans of the same person look alike.*
4. **The hidden group.** Think of a model that spots fake reviews. Which groups can end up on both sides? Write down at least three. *Hint: who writes, about what, when.*

**Done when** you have taken a public notebook with excellent results and found a leak, showing the score before and after, or documented six checks that found nothing.

## Check your understanding

**1. You tried 200 models on the validation set and keep the best one, which scores 91%. What do you expect on the test set?**

- **A.** Probably a slightly lower result, because the best was also lucky
- **B.** Exactly 91%
- **C.** A higher result, because it is the best model

<details>
<summary>Answer</summary>

**A.** Picking the highest of many scores rewards luck too. In the lesson, 500 models that answer at random reach 60.5%.

</details>

**2. A model reads X-rays. Each patient has ten. How do you split the data?**

- **A.** At random, X-ray by X-ray
- **B.** Keeping all the X-rays of a patient on the same side
- **C.** Putting five X-rays of each patient on each side

<details>
<summary>Answer</summary>

**B.** The model will work on new patients, so the exam must contain new patients. Otherwise it can recognise the person instead of the illness.

</details>

**3. You want to forecast next week's sales. Why not split the days at random?**

- **A.** Because there are too few days
- **B.** Because the library does not allow it
- **C.** Because each test day would sit next to days already seen, while the real future does not

<details>
<summary>Answer</summary>

**C.** Guessing a day between yesterday and tomorrow is easy. In our example the error goes from 0.76 to 8.91 when the exam is really in the future.

</details>

**4. You choose the 20 best columns using all the data, then run cross-validation. What happens?**

- **A.** Nothing, cross-validation protects from everything
- **B.** The score is inflated, because the exam's answers already influenced the choice
- **C.** The score is too low

<details>
<summary>Answer</summary>

**B.** With random data you reach 79% instead of 50%. Everything that learns from the data must be redone inside each round.

</details>

**5. A single column, on its own, perfectly tells who leaves from who stays. What is the first thing to do?**

- **A.** Celebrate and send the model to production
- **B.** Delete it at once without looking
- **C.** Ask when and by whom it is written, relative to the moment of the prediction

<details>
<summary>Answer</summary>

**C.** It is often filled in after the event, like the account closing date. Sometimes, though, it is legitimate: that is why you check before removing it.

</details>

## Go deeper

- [scikit-learn: Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- [scikit-learn: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Leakage and the Reproducibility Crisis in ML-based Science](https://reproducible.cs.princeton.edu/)

---

[← 20. Transfer learning: starting from a network that already knows how to look](../20-transfer-learning/README.md) &nbsp;·&nbsp; [22. Precision, recall and the other metrics →](../22-classification-metrics/README.md)
