[Computer Vision Engineer from scratch](../../../README.md) / [MLOps: making the system last](../README.md)

# Training pipelines: from a notebook to a reliable process

A model has to be retrained every month, by someone who is not you. You turn the notebook into seven steps that check the data, stop when something is off and publish only better models.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/42-ml-pipelines/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/ml-pipelines)

## Why you need it

You trained a model that predicts which customers are about to cancel their subscription. It works, and the company uses it. A month later they ask you to update it with the new data. You reopen the notebook: the cells must be run in an order you do not remember, the data file is called `final_data_v3_ok.csv`, and one line says "change here by hand".

You manage anyway, in an afternoon. Then next month comes. Then you go on holiday.

A **pipeline** is the same work turned into a sequence of steps that starts with a single command and always gives the same result. It does not make the model smarter. It does three things a notebook does not:

- it **stops** when the data are broken, instead of learning from rubbish;
- it **compares** the new model with the one in use and keeps the better one;
- it **notes down** what it produced and how to make it again.

In this lesson you build a complete one, with the same ideas you find in the tools used in companies.

## How it works

### Seven steps, two emergency exits

![The seven steps of the pipeline](figures/flow.en.svg)

*If the data are broken you stop at once. If the new model is not better, the old one stays.*

Each step receives something and produces something. This rule, which looks trivial, is the one that matters most: a step must not depend on variables left in memory or on files changed by hand. That way you can run it again alone, test it, replace it.

A set of steps linked by "first this, then that", with no closed loops, is called a **DAG** (directed acyclic graph). It is the word you will find in all the tools.

### The contract on the data

The data come from others: a management system, a website, another team. One day someone changes a unit of measure, and nobody tells you. The **contract** is the list of what you expect: which columns, with which values, how many rows, how many missing values at most.

![Age in years and age in months](figures/contract.en.svg)

*If a system starts writing age in months, almost all the values leave the allowed range.*

A broken rule **stops** the pipeline. It looks strict, but last month's model is still there working: using it one more day costs far less than replacing it with one trained on wrong data.

### An exam that does not change

To compare models trained in different months you need a group of customers that neither has ever seen. If you choose it at random each time, those in the exam in January end up in the training set in February, and the comparisons are no longer valid.

The solution is to let the **customer code** decide. A **hash** function turns a text into a huge number that looks random, but is always the same for the same text. Divide by 5 and look at the remainder:

$$
\text{group}(c) = \text{hash}(c) \bmod 5
$$

$\bmod 5$ is the remainder of the division by 5: it is 0, 1, 2, 3 or 4. Those with 0 go to the exam, about one customer in five.

![Customers split into five groups](figures/buckets.en.svg)

*New customers find their place without moving anyone.*

### The gate

The last step before publishing is a condition, the **quality gate**:

$$
\text{publish if} \quad s_{\text{new}} > s_{\text{in use}} + \delta
$$

$s$ is the score on the **same** exam, and $\delta$ (delta) the smallest improvement worth the trouble. Without $\delta$ you would change model for differences due to chance.

![Three models at the gate](figures/gate.en.svg)

*The third model is identical to the second: there is no reason to replace it.*

### Redoing only what is needed

Preparing the data can take hours. If you only change a setting of the model, starting from scratch is pointless. Many tools compute a **fingerprint** of each step: code, settings and input data. If the fingerprint equals last time's, they reuse the saved result. It is called **caching**.

![What is run again after a change](figures/cache.en.svg)

*New parameters: data and checks are still valid, training and exam are done again.*

## Build it

### Step 1: loading and recognising the data

`load` pretends to be a query to the company database: 6,000 customers with age, calls to support, bill and plan. `fingerprint` sums up the whole table in ten characters.

```python
import hashlib
import numpy as np, pandas as pd

def load(month=0, n=6000):                                 # stands for a database query
    rng = np.random.default_rng(month)
    d = pd.DataFrame({"customer": np.arange(n), "age": rng.integers(18, 90, n),
                      "calls": rng.poisson(1.5, n), "bill": rng.normal(40, 12, n).round(2),
                      "plan": rng.choice(["basic", "family", "pro"], n)})
    score = 0.9 * d["calls"] - 0.03 * d["age"] + (d["plan"] == "basic") - 1.2
    d["left"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
    return d

def fingerprint(d):                                        # a short code that identifies the data
    return hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()[:10]

data = load()
print(data.head(3).to_string(index=False))
changed = data.copy()
changed.loc[0, "age"] += 1
print("same data:", fingerprint(load()) == fingerprint(data),
      "  one value changed:", fingerprint(changed) == fingerprint(data))
```
```text
 customer  age  calls  bill   plan  left
        0   79      0 37.97 family     0
        1   63      1 48.07  basic     0
        2   54      1 51.43  basic     0
same data: True   one value changed: False
```

Change just **one value** out of thousands and the fingerprint is different. If a year from now two people have the same fingerprint, they are looking at the same data. SHA-256 is the algorithm that computes it; `[:10]` keeps the first ten characters, enough to tell versions apart.

### Step 2: the check

A function that returns the list of problems. Empty means "all good".

```python
RULES = {"age": (16, 110), "calls": (0, 100), "bill": (-50, 500)}
PLANS = {"basic", "family", "pro"}

def check(d):
    problems = [f"column '{c}' is missing" for c in [*RULES, "plan", "left"] if c not in d]
    if problems:
        return problems
    for c, (low, high) in RULES.items():
        outside = (~d[c].dropna().between(low, high)).sum()
        if outside:
            problems.append(f"{c}: {outside} values outside {low}-{high}")
    for c, share in d.isna().mean().items():
        if share > 0.05:
            problems.append(f"{c}: {share:.0%} missing")
    if set(d["plan"].dropna()) - PLANS:
        problems.append(f"plan: unknown {sorted(set(d['plan'].dropna()) - PLANS)}")
    if len(d) < 1000:
        problems.append(f"only {len(d)} rows")
    return problems

print("good data:", check(data))
print("in months:", check(data.assign(age=data["age"] * 12)))
print("half gone:", check(data.assign(bill=data["bill"].where(data.index % 2 == 0))))
print("new name: ", check(data.rename(columns={"calls": "n_calls"})))
```
```text
good data: []
in months: ['age: 6000 values outside 16-110']
half gone: ['bill: 50% missing']
new name:  ["column 'calls' is missing"]
```

Three failures that really happen: a changed unit, half of the values gone, a renamed column. In all three cases the message says **what** is wrong and **how much**. "Invalid data" would not help whoever has to act at eight in the morning.

`~` in front of a condition means "not". `between(low, high)` is true for the values in the range.

### Step 3: who takes the exam

`int(..., 16)` turns the hash, written in base 16, into a whole number. `% 5` is the remainder of the division.

```python
def exam(d):                                               # True for the customers of the exam
    code = d["customer"].map(lambda c: int(hashlib.sha256(str(c).encode()).hexdigest(), 16) % 5)
    return code == 0

more = load(n=9000)                                        # a year later: 3,000 new customers
shuffled = np.random.default_rng(0).permutation(9000) < 1800
print(f"exam: {exam(data).mean():.1%} of the customers")
print("with the hash, who changed side:", (exam(data) != exam(more)[:6000]).sum())
before = np.random.default_rng(0).permutation(6000) < 1200
print("with a random split:            ", (before != shuffled[:6000]).sum())
```
```text
exam: 20.3% of the customers
with the hash, who changed side: 0
with a random split:             1901
```

20.3% of the customers end up in the exam. When another 3,000 arrive, with the hash **none** of the old ones change group. With a random split 1,901 out of 6,000 do, even if the seed is the same: the length of the list changed, and with it the whole shuffle.

### Step 4: training and examining

The preparation of the columns is **inside** the model: this way it is repeated identically in production, without rewriting it. The score is average precision, suitable when the interesting class is the less common one.

```python
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

INPUTS = ["age", "calls", "bill", "plan"]

def train(d, params):
    prepare = make_column_transformer(
        (SimpleImputer(strategy="median"), ["age", "calls", "bill"]),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["plan"]))
    model = make_pipeline(prepare, HistGradientBoostingClassifier(random_state=0, **params))
    return model.fit(d[INPUTS], d["left"])

def evaluate(model, d):
    return average_precision_score(d["left"], model.predict_proba(d[INPUTS])[:, 1])

side = exam(data)
first, second = (evaluate(train(data[~side], {"max_iter": 60}), data[side]) for _ in range(2))
print(f"{first:.4f} and {second:.4f}: trained twice, same result: {first == second}")
print(f"answering at random: {data[side]['left'].mean():.4f}")
```
```text
0.6129 and 0.6129: trained twice, same result: True
answering at random: 0.2959
```

Two training runs with the same data and the same seed give the same number, to the fourth digit. It is the property that makes everything else possible: if the result changed by itself, you would never know whether your change deserves the credit.

The score, 0.613, should be compared with 0.296, that of answering at random.

### Step 5: saving and deciding

`decide` makes **the model in use too** take the exam again. `save` writes a temporary file first and then renames it: `os.replace` is an operation that either happens completely or not at all, so nobody will ever read a half-written model.

```python
import json, os, pathlib, tempfile
import joblib

store = pathlib.Path(tempfile.mkdtemp())                   # the folder of the approved models

def save(model, sheet):
    temporary = store / "writing.joblib"
    joblib.dump(model, temporary)
    os.replace(temporary, store / "model.joblib")          # all or nothing: never half a file
    (store / "sheet.json").write_text(json.dumps(sheet, indent=1))

def decide(new, d, min_gain=0.002):
    if not (store / "model.joblib").exists():
        return True, "first model"
    old, new = evaluate(joblib.load(store / "model.joblib"), d), evaluate(new, d)
    return new > old + min_gain, f"new {new:.3f}, in production {old:.3f}, same exam"

print(decide(train(data[~side], {"max_iter": 60}), data[side]))
```
```text
(True, 'first model')
```

There is nothing in production yet, so the first model passes. The others will have to earn it.

### Step 6: the whole pipeline

`run` lines up the steps. We try four different days: a weak first model, a better one, the same one again, and finally the broken data.

```python
def run(d, params):
    problems = check(d)
    if problems:
        return "STOPPED   " + "; ".join(problems)
    side = exam(d)
    model = train(d[~side], params)
    good, reason = decide(model, d[side])
    if not good:
        return "REJECTED  " + reason
    save(model, {"score": round(evaluate(model, d[side]), 4), "params": params,
                 "rows": len(d), "data": fingerprint(d)})
    return "APPROVED  " + reason

print(run(data, {"max_iter": 3}))
print(run(data, {"max_iter": 60, "learning_rate": 0.05}))
print(run(data, {"max_iter": 60, "learning_rate": 0.05}))
print(run(data.assign(age=data["age"] * 12), {"max_iter": 60}))
print((store / "sheet.json").read_text())
```
```text
APPROVED  first model
APPROVED  new 0.624, in production 0.605, same exam
REJECTED  new 0.624, in production 0.624, same exam
STOPPED   age: 6000 values outside 16-110
{
 "score": 0.6238,
 "params": {
  "max_iter": 60,
  "learning_rate": 0.05
 },
 "rows": 6000,
 "data": "25003b287c"
}
```

Two approved, one rejected because it does not improve, one stopped before even starting. Nobody had to look at a chart.

Below is the **sheet** of the model in use: score, settings, number of rows, fingerprint of the data. In a real project you would add the code version (the Git commit), the date and the name of whoever launched the training.

### Step 7: running again without damage

On Monday night the pipeline stops halfway, on Tuesday morning you launch it again. What happens to the rows already written?

```python
warehouse = []                                             # a table where results are written

def publish(day, rows, append):
    if not append:
        warehouse[:] = [r for r in warehouse if r[0] != day]   # first remove that day
    warehouse.extend((day, r) for r in rows)

for append in (True, False):
    warehouse.clear()
    publish("Monday", range(100), append)
    publish("Monday", range(100), append)                  # it had failed halfway: run it again
    print("adding:      " if append else "overwriting: ", len(warehouse), "rows for 100 customers")
```
```text
adding:       200 rows for 100 customers
overwriting:  100 rows for 100 customers
```

![Adding or overwriting](figures/rerun.en.svg)

*Overwriting the whole day makes a second attempt harmless.*

An operation you can repeat without changing the result is called **idempotent**. Design every step that writes something this way: sooner or later it will run twice.

Run it: `python learn.py run 42`.

## In production

### How to begin from a notebook

You do not have to rewrite everything in a week. An order that works:

1. restart the notebook and run it from start to end. If it breaks, you have found the first hidden dependency;
2. turn each group of cells into a function, with explicit inputs and outputs;
3. move the functions into a `.py` file and keep only the charts in the notebook;
4. add the data check, then the fixed exam, then the gate;
5. only at the end choose a tool to start it by itself.

After point 3 you have already solved half of the problems.

### Who starts it

A command is fine as long as you launch it. Then you need an **orchestrator**: a program that starts the steps at set times, retries the failed ones, warns someone and shows how far each run has got. With Prefect our pipeline would become:

```python
from prefect import flow, task

@task(retries=3, retry_delay_seconds=60)
def load_customers(month): ...

@task
def check_customers(d):
    problems = check(d)
    if problems:
        raise ValueError("; ".join(problems))          # this run is marked as failed

@flow
def monthly_training(month):
    d = load_customers(month)
    check_customers(d)
    model = train_model(d)
    publish_if_better(model, d)
```

Notice where the automatic retries are: only on loading, which can fail because the network is slow. Retrying a data check is useless, the data would still be broken.

### Which tool

| Tool | When it makes sense |
|---|---|
| A script and `cron` | One model, one person. It works for longer than people think |
| DVC | You want data versions and caching, tied to Git |
| Airflow, Prefect, Dagster | Many pipelines, schedules, dependencies between teams |
| SageMaker Pipelines, Vertex AI Pipelines | You are already on that cloud and training needs large machines |

Start from the simplest. Changing orchestrator is easy if the steps are clean functions, almost impossible if the logic is scattered in its configuration.

SageMaker Pipelines has the same pieces you built: a processing step, a training step, an evaluation step, a **condition** and the registration of the model. The names change, not the ideas.

### When to retrain

- **On a calendar**, every week or every month: predictable, easy to explain.
- **When it gets worse**: if a metric falls below a threshold. You need monitoring, the topic of a later lesson.
- **When the world changes**: a new product, a new law, a new country.

Start with the calendar. The gate keeps one training run too many from doing damage.

### Where to keep the models

The `store` folder here is temporary. In companies you use a **model registry**, an archive where each version has its sheet and a movable label points to the one in use. Going back means moving the label, not retraining. You will meet it in the next lesson with MLflow.

## Where it breaks

**The checks warn but do not stop.** Nobody reads a message among a thousand log lines. If a rule matters, it must block. If it does not matter, remove it.

**Rules that are too tight.** If the pipeline stops every week for nothing, someone will turn off the checks. Choose the ranges by looking at at least a year of data.

**The old model with its old mark.** Comparing today's 0.624 with 0.619 from a month ago mixes the quality of the models with the difficulty of the exam. Same exam for both.

**The exam gets old.** After a year the customers of the exam no longer resemble the current ones. With the hash new customers join by themselves, but remember to remove those that are too old.

**Steps that talk in secret.** Training reads a file that another step wrote "for convenience". It works until the order changes. What is needed is passed explicitly.

**Library versions not pinned.** Same code, same data, different result: someone updated scikit-learn. Pin the versions and write them on the sheet.

## Key terms

| Term | What it means |
|---|---|
| Pipeline | A sequence of steps started with a single command |
| DAG | The steps and their dependencies, with no closed loops |
| Data contract | The list of what you expect from incoming data |
| Hash | A function that turns a text into a code, always the same |
| Fingerprint | A short code that identifies a version of the data |
| Quality gate | The condition a model must pass to be published |
| Caching | Reusing a result already computed if nothing changed |
| Idempotent | That gives the same result even if run several times |
| Orchestrator | The program that starts, retries and watches the steps |
| Model registry | The archive of models, with versions and sheets |

## Exercise: Run only what changed

A small pipeline that remembers the results already computed.

- **`fingerprint`** computes the fingerprint of a step from the code of the function, the parameters and the fingerprints of the previous steps. If even one of the three changes, the fingerprint changes. *Hint: `inspect.getsource(fn)` gives the text of the function, and `json.dumps(..., sort_keys=True)` makes the order of the parameters irrelevant.*
- **`Pipeline.run`** returns the result of a step. If its fingerprint is already in the store it reads it back from disk, otherwise it first runs the steps it depends on. It adds to `executed` the name of each step really run. *Hint: compute all the fingerprints first, without running anything; only then decide what is needed.*

Two cases to handle. If A depends on B and B on A, the function must raise a `ValueError` instead of running forever. And a step interrupted halfway must not leave a broken file: write to a temporary file and rename it only at the end.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 42
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** With `hash(c) mod 10`, which values would you assign to a 30% exam? What happens to those in the 10% exam if you enlarge it later? *Hint: if the 10% exam is group 0, use 0, 1 and 2: the old ones stay in.*
2. **One more rule.** Add to `check` a rule on the share of cancellations: if it is below 10% or above 60% the pipeline stops. *Hint: `d["left"].mean()`, but only if the column exists.*
3. **The step back.** Make `save` keep the previous model too, and write a `rollback()` function. *Hint: rename `model.joblib` to `previous.joblib` before writing the new one.*
4. **Worse for nobody.** Make the gate stricter: the new model must not lose more than 0.03 in any of the three plans. *Hint: a loop over `d["plan"].unique()` that calls `evaluate` on each group.*

**Done when** another person downloads your project, launches a single command and gets the same score, and when you spoil a file on purpose the pipeline stops with a message people understand.

## Check your understanding

**1. The age column arrives in months instead of years. What happens without data checks?**

- **A.** Python stops with an error
- **B.** The model fixes the unit by itself
- **C.** Training succeeds and the new model is worse, with no warning

<details>
<summary>Answer</summary>

**C.** For the code 480 is a number like any other. You need a rule that says which values make sense.

</details>

**2. Why split customers with a hash of the customer code and not at random?**

- **A.** Because a customer then stays in the same group forever, even when others arrive
- **B.** Because the hash is faster
- **C.** Because the groups come out exactly equal

<details>
<summary>Answer</summary>

**A.** In the lesson, with the random split 1,901 customers out of 6,000 change group when the data grow. With the hash none do.

</details>

**3. The new model scored 0.624 and the one in production, a month ago, 0.619. Do you publish it?**

- **A.** Yes, it is higher
- **B.** First you have both take the exam again, on the same data of today
- **C.** No, never change a model that works

<details>
<summary>Answer</summary>

**B.** Two scores from different exams cannot be compared: maybe this month the exam was easier.

</details>

**4. A step that writes results stops halfway and is launched again. How do you avoid duplicate rows?**

- **A.** By always writing at the end of the table
- **B.** By asking someone to delete them by hand
- **C.** By having it rewrite that day's portion from scratch

<details>
<summary>Answer</summary>

**C.** An idempotent operation gives the same result whether you run it once or ten times.

</details>

**5. What does the sheet saved next to the model contain?**

- **A.** Only the date
- **B.** Score, settings, fingerprint of the data, code version: what is needed to make it again
- **C.** A copy of all the data

<details>
<summary>Answer</summary>

**B.** In six months someone will ask why the model decided that. Without a sheet you cannot answer.

</details>

## Go deeper

- [Google: Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
- [DVC: Data Pipelines](https://dvc.org/doc/start/data-pipelines/data-pipelines)
- [Prefect: Quickstart](https://docs.prefect.io/v3/get-started/quickstart)

---

[← 41. Model serving: making a model available to an app](../../07-computer-vision-in-production/41-model-serving/README.md) &nbsp;·&nbsp; [43. Experiments: tracking them and comparing them well →](../43-experiment-tracking/README.md)
