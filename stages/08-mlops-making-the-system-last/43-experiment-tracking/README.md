[Computer Vision Engineer from scratch](../../../README.md) / [MLOps: making the system last](../README.md)

# Experiments: tracking them and comparing them well

After thirty tries nobody remembers which was the best, or why. You build a logbook, learn to search for settings methodically and to tell a real improvement from a stroke of luck.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 135 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/43-experiment-tracking/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/experiment-tracking)

## Why you need it

On Friday evening you got 89%. On Monday you try again and get 86%. Did you change something? The learning rate, perhaps. Or the version of the data. Or nothing, and it was luck.

Building a model means making dozens of tries: another feature, another algorithm, another setting. Without a logbook, after the tenth you no longer know what you tried. And there is a risk worse than forgetting: **convincing yourself** you found an improvement that does not exist. If you try enough things, one will seem to work by pure chance.

This lesson treats experiments the way scientists do: you write down first what you expect, change one thing, measure, note everything. You will learn:

- to build a logbook with a database that lives in a file;
- to search for the best settings without trying them all;
- to understand how much the winner owes to luck;
- to compare two models honestly.

## How it works

### What to write down

![The card of an experiment](figures/card.en.svg)

*Three questions: what I wanted to find out, what I used, what I decided.*

The first row is the most neglected. The **hypothesis** is written **before** seeing the result: "I think boosting beats the forest, because the relationships are complicated". If the result contradicts you, you learnt something. If you write the explanation afterwards, it will fit any number.

The three blue rows serve to repeat the experiment: code, data, settings. The **seed** is the number that starts the random generator. The last row is the decision: in three months you will want to know not only the numbers, but what you concluded from them.

### Parameters and hyperparameters

**Parameters** are found by the algorithm during training: the weights, the questions of the trees. **Hyperparameters** are chosen by you beforehand: the learning rate, the depth of the trees, how many to use. Searching for them is called **tuning**.

### A scale that multiplies

Some hyperparameters work by ratios. Between 0.001 and 0.01 there is a huge difference, between 0.901 and 0.91 none. That is why you choose the **exponent** at random, not the value:

$$
\eta = 10^{\,u}
\qquad \text{with } u \text{ at random between } -4 \text{ and } 0
$$

$\eta$ (eta) is the learning rate. With $u = -4$ it is 0.0001, with $u = -2$ it is 0.01, with $u = 0$ it is 1.

![Learning rates chosen on two scales](figures/scales.en.svg)

*On the normal scale almost all the tries fall between 0.1 and 1. On the logarithmic one they cover the whole space.*

### Grid or chance

With two hyperparameters a **grid** comes naturally: three values of one by three of the other, nine tries. But usually mostly one of the two matters, and you do not know which.

![Nine tries with the grid and at random](figures/gridrandom.en.svg)

*The curve above shows how good each learning rate is. The grid tries three and misses the peak. At random you try nine.*

That is why **random search** is a good starting point: it is simple, you can stop it whenever you like and it does not waste tries on the setting that does not matter.

### How many tries are enough

Suppose you are happy with a setting among the best 5% of all the possible ones. Each random try has a 95% probability of missing it. The probability of hitting it at least once in $n$ tries is therefore

$$
1 - 0.95^{\,n}
$$

With 10 tries it is 40%, with 30 it is 79%, with 60 it is 95%. The nice part is that the number of hyperparameters does not appear: 60 tries are enough with two as with ten. After that, each extra try adds very little.

### The winner's curse

Every score is a measurement with a bit of noise. If $\hat{s}$ is the observed score, $s$ the real quality and $\varepsilon$ (epsilon) chance,

$$
\hat{s} = s + \varepsilon
$$

When you choose the highest score among many, you choose partly the quality and partly a lucky $\varepsilon$. The more tries you make, the more luck weighs.

![The best score as the tries grow](figures/winner.en.svg)

*All the settings are really worth 88%. Yet the best of 200 seems to be at almost 92%.*

That is why the test set exists: you use it **once**, on the winner, to know what it is really worth.

### Comparing in pairs

Two models are tried on the **same** splits of the data, and you look at the difference in each. If $d_1, \dots, d_n$ are the differences and $\bar{d}$ their average, the 95% interval is

$$
\bar{d} \pm t \cdot \frac{s_d}{\sqrt{n}}
$$

$s_d$ is the standard deviation of the differences. $t$ with ten measurements is 2.26: it is a bit larger than the 1.96 you know because ten measurements are few. If the interval does not contain zero, the difference is probably real.

![Forest and boosting on ten splits](figures/paired.en.svg)

*The scores go up and down together: some splits are harder for everyone. The distance between the two, instead, always has the same sign.*

## Build it

### Step 1: the logbook

SQLite is a database that lives in a single file and is already part of Python. One table, one row per experiment.

```python
import json, sqlite3, subprocess
import numpy as np

db = sqlite3.connect(":memory:")                           # in a real project: a file, runs.db
db.execute("""CREATE TABLE runs (id INTEGER PRIMARY KEY, hypothesis TEXT, code TEXT,
              model TEXT, params TEXT, seed INTEGER, score REAL)""")

def code_version():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "not in git"

def track(hypothesis, model, params, seed, score):
    row = (hypothesis, code_version(), model, json.dumps(params, sort_keys=True), seed, score)
    db.execute("""INSERT INTO runs (hypothesis, code, model, params, seed, score)
                  VALUES (?,?,?,?,?,?)""", row)

track("just a try, to see if it writes", "none", {"depth": 3}, 0, 0.5)
print(db.execute("SELECT hypothesis, params, score FROM runs").fetchone())
```
```text
('just a try, to see if it writes', '{"depth": 3}', 0.5)
```

`code_version` asks Git for the short code of the current commit. The settings are saved as JSON text, so each experiment can have different ones. The question marks in `VALUES (?,?,…)` are the places where the database inserts the values: you never build the query by pasting pieces of text.

Why not a spreadsheet? Because it would have to be filled in by hand, and after a week nobody would do it any more.

### Step 2: first the order of magnitude

Before looking for the perfect value, look for the area. Five learning rates, each about ten times the previous one.

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

X, y = make_classification(3000, 20, n_informative=6, flip_y=0.1, random_state=0)
Xdev, Xte, ydev, yte = train_test_split(X, y, test_size=1000, random_state=0)
Xtr, Xva, ytr, yva = train_test_split(Xdev, ydev, test_size=500, random_state=1)

def boosting(params, seed=0, X=Xtr, y=ytr):
    model = HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **params)
    return model.fit(X, y)

print("learning rate   accuracy on validation")
for lr in (0.001, 0.01, 0.1, 1.0, 3.0):
    score = boosting({"learning_rate": lr, "max_iter": 60}).score(Xva, yva)
    track("which order of magnitude?", "boosting", {"learning_rate": lr}, 0, score)
    print(f"{lr:13g}   {score:.3f}")
```
```text
learning rate   accuracy on validation
        0.001   0.822
         0.01   0.882
          0.1   0.880
            1   0.852
            3   0.694
```

It goes badly at the ends: 0.822 with steps that are too small, 0.694 with huge ones. In the middle, between 0.01 and 0.1, hardly any difference. Five tries were enough to know where to look, and to find out that chasing the third decimal digit would be wasted time.

### Step 3: grid against chance

A made-up function whose maximum we know: only the learning rate matters, the other setting is useless. We measure how close we get to the maximum with the same number of tries. Zero is perfect.

```python
rng = np.random.default_rng(0)
def quality(lr, useless): return -(np.log10(lr) + 1.3) ** 2   # only the first one matters

def grid(n):                                               # n x n values, evenly spaced
    return [(a, b) for a in np.logspace(-4, 0, n) for b in np.linspace(0, 1, n)]
def at_random(n):                                          # the same number of tries, at random
    return list(zip(10 ** rng.uniform(-4, 0, n * n), rng.uniform(0, 1, n * n)))

for n in (3, 4, 5):
    by_grid = max(quality(*p) for p in grid(n))
    by_chance = np.mean([max(quality(*p) for p in at_random(n)) for _ in range(2000)])
    print(f"{n * n:2d} tries: distance from the best, grid {-by_grid:.3f}, random {-by_chance:.3f}")
normal, logarithmic = rng.uniform(0.0001, 1, 10_000), 10 ** rng.uniform(-4, 0, 10_000)
print(f"tries below 0.01: {np.mean(normal < 0.01):.0%} on a normal scale, "
      f"{np.mean(logarithmic < 0.01):.0%} on a logarithmic one")
```
```text
 9 tries: distance from the best, grid 0.490, random 0.071
16 tries: distance from the best, grid 0.001, random 0.026
25 tries: distance from the best, grid 0.090, random 0.011
tries below 0.01: 1% on a normal scale, 50% on a logarithmic one
```

With 9 tries the grid stays far away, 0.490 against 0.071. With 25 too. With 16, instead, it wins: by chance one of its four values falls right next to the maximum. The grid depends on where its lines happen to be, random search is more **regular**.

The last line confirms the other idea: on a normal scale only 1% of the tries explore the values below 0.01, on the logarithmic one half do.

### Step 4: the real search

25 combinations at random, all recorded. Then a query to read the best ones.

```python
def draw():
    return {"learning_rate": round(float(10 ** rng.uniform(-2.5, 0)), 4),
            "max_leaf_nodes": int(rng.integers(4, 64)), "max_iter": 60}

for _ in range(25):
    params = draw()
    track("random search", "boosting", params, 0, boosting(params).score(Xva, yva))

print("the three best of 25:")
for score, params in db.execute("""SELECT score, params FROM runs
        WHERE hypothesis = 'random search' ORDER BY score DESC LIMIT 3"""):
    print(f"  {score:.3f}  {params}")
best = json.loads(db.execute("""SELECT params FROM runs WHERE hypothesis = 'random search'
                                ORDER BY score DESC""").fetchone()[0])
print(f"best on validation, measured on the test set: {boosting(best).score(Xte, yte):.3f}")
```
```text
the three best of 25:
  0.888  {"learning_rate": 0.0197, "max_iter": 60, "max_leaf_nodes": 42}
  0.888  {"learning_rate": 0.0186, "max_iter": 60, "max_leaf_nodes": 32}
  0.886  {"learning_rate": 0.0545, "max_iter": 60, "max_leaf_nodes": 21}
best on validation, measured on the test set: 0.864
```

The first three are almost level, with settings that differ from one another. It is a sign that the good area is wide: no need to be obsessive.

Then the moment of truth: the best goes from 0.888 on validation to **0.864** on the test set. Nothing broke. It is the winner's curse.

### Step 5: winning by chance

Let us isolate the effect: 200 **identical** settings, all right 88% of the time, measured on 500 examples.

```python
lucky = rng.binomial(500, 0.88, size=(2000, 200)) / 500    # 200 settings, all worth 88%
for tried in (1, 10, 50, 200):
    seen = lucky[:, :tried].max(1).mean()
    print(f"best of {tried:3d} identical settings: {seen:.1%} on validation")
```
```text
best of   1 identical settings: 88.1% on validation
best of  10 identical settings: 90.2% on validation
best of  50 identical settings: 91.2% on validation
best of 200 identical settings: 91.8% on validation
```

None is better than the others, yet the winner seems to be at 91.8%. Almost four points of pure luck. Keep it in mind next time an article or a colleague announces a record obtained after hundreds of tries.

### Step 6: an honest comparison

The hypothesis: boosting, just tuned, beats a random forest left as it is. Ten different splits of the data, the same for both.

```python
from sklearn.ensemble import RandomForestClassifier

forest, boosted = [], []
for seed in range(10):                                     # ten different splits of the same data
    A, B, a, b = train_test_split(Xdev, ydev, test_size=0.3, random_state=seed)
    forest.append(RandomForestClassifier(100, random_state=seed).fit(A, a).score(B, b))
    boosted.append(boosting(best, seed, A, a).score(B, b))
    track("boosting beats the forest", "forest", {}, seed, forest[-1])
    track("boosting beats the forest", "boosting", best, seed, boosted[-1])
forest, boosted = np.array(forest), np.array(boosted)
gap = boosted - forest
margin = lambda s: 2.26 * s / np.sqrt(10)                  # 95%, with ten measurements
print("forest  ", forest.round(3))
print("boosting", boosted.round(3))
print(f"forest {forest.mean():.3f} ± {margin(forest.std(ddof=1)):.3f}, "
      f"boosting {boosted.mean():.3f} ± {margin(boosted.std(ddof=1)):.3f}")
print(f"difference {gap.mean():+.4f} ± {margin(gap.std(ddof=1)):.4f}, "
      f"boosting wins {(gap > 0).sum()} times out of 10")
```
```text
forest   [0.873 0.87  0.878 0.852 0.878 0.878 0.847 0.883 0.87  0.882]
boosting [0.85  0.862 0.872 0.845 0.86  0.87  0.837 0.87  0.853 0.868]
forest 0.871 ± 0.009, boosting 0.859 ± 0.009
difference -0.0125 ± 0.0040, boosting wins 0 times out of 10
```

Wrong hypothesis: the forest wins **ten times out of ten**. Looking only at the averages, 87.1 ± 0.9 against 85.9 ± 0.9, the two intervals would almost touch and you would have doubts. The difference instead is −1.25 ± 0.4 points: zero is far away.

It happens: on these data, with few examples and 60 trees, boosting is not the best choice. The logbook now says so, and nobody will have to try again in six months.

One caution: the ten splits partly use the same examples, so they are not fully independent and the interval is a bit optimistic. With such a clear difference it does not change the conclusion. With a small one, be careful.

### Step 7: giving up early on the bad ones

Trying 27 settings to the end is expensive. With **successive halving** you start by giving a little to everyone, keep the best third, give it three times as much and repeat.

```python
candidates, trees, spent = [draw() for _ in range(27)], 10, 0
while len(candidates) > 1:                                 # a third goes on, with 3 times the trees
    scored = [(boosting(p | {"max_iter": trees}).score(Xva, yva), i, p)
              for i, p in enumerate(candidates)]
    spent += trees * len(candidates)
    print(f"{len(candidates):2d} settings with {trees:3d} trees, best {max(scored)[0]:.3f}")
    candidates = [p for _, _, p in sorted(scored, reverse=True)[:len(candidates) // 3]]
    trees *= 3
print(f"{spent} trees grown instead of {27 * 90}")
```
```text
27 settings with  10 trees, best 0.888
 9 settings with  30 trees, best 0.886
 3 settings with  90 trees, best 0.894
810 trees grown instead of 2430
```

![Successive halving](figures/halving.en.svg)

*In yellow those who go through to the next round.*

810 trees instead of 2,430: a third of the work. The risk is discarding a setting that starts slowly and finishes strongly, typical of low learning rates. That is why the first round must not be too short.

Run it: `python learn.py run 43`.

## In production

### MLflow: the same logbook, for a team

**MLflow** is the most widely used open source tool for this job. It adds a web page to compare runs, the archive of models and a shared server.

```python
import mlflow

mlflow.set_experiment("churn")
with mlflow.start_run():
    mlflow.set_tag("hypothesis", "boosting beats the forest on 3,000 customers")
    mlflow.log_params(params)
    model.fit(X_train, y_train)
    mlflow.log_metric("average_precision", score)
    mlflow.sklearn.log_model(sk_model=model, name="model", registered_model_name="churn")
```

The **model registry** keeps the versions of each model and some movable labels, the **aliases**. The app always loads "the champion model", and changing version means moving the label:

```python
client = mlflow.MlflowClient()
client.set_registered_model_alias("churn", "champion", 7)
live = mlflow.sklearn.load_model("models:/churn@champion")
```

### Optuna: searching and learning

Random search does not learn from earlier tries. **Optuna** does: it proposes values close to those that worked and stops hopeless tries early (*pruning*).

```python
import optuna

def objective(trial):
    params = {"learning_rate": trial.suggest_float("learning_rate", 1e-3, 1, log=True),
              "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 4, 64, log=True)}
    return cross_val_score(HistGradientBoostingClassifier(**params), X, y).mean()

study = optuna.create_study(direction="maximize", study_name="churn",
                            storage="sqlite:///optuna.db", load_if_exists=True)
study.optimize(objective, n_trials=50)
```

`log=True` is the logarithmic scale we talked about. `storage` saves everything in a file: if the computer shuts down, the search resumes from where it was.

### Where to invest your time

| What | Typical gain |
|---|---|
| Fixing data and labels | Often the largest |
| A feature that captures something new | Large |
| Another type of model | Medium |
| Refining the hyperparameters | Small, after the first tries |

It is common experience, not a law. Still, it explains why it pays to stop tuning early: twenty or thirty tries, then back to the data.

### Team rules

- An experiment without a hypothesis is not launched.
- The test set is touched by one person only, at the end.
- Failures stay in the logbook too: they help you avoid repeating them.
- Every result shown to someone has a link to its row.

## Where it breaks

**You choose on the test set.** If you try 30 models and keep the one that is best on the test set, the test set has become a validation set. The number you report is inflated, and you no longer have a way to know it.

**One try per model.** With a single seed you do not know whether a one-point difference is merit or luck. At least five repetitions when the decision matters.

**A tuned model against one left as it is.** If you devote fifty tries to your idea and none to the rival, you almost always win. In the lesson the forest won despite the handicap.

**You record the numbers but not the data.** "Accuracy 0.91" without knowing on which version is useless. Save the fingerprint you learnt to compute in the lesson on pipelines.

**You change several things at once.** It improves, but because of which of the four changes? Sometimes three help and one hurts.

**The best value is on the edge.** If you searched between 0.01 and 0.1 and 0.1 wins, maybe the maximum is outside. Widen and try again.

## Key terms

| Term | What it means |
|---|---|
| Run | A single execution, with its row in the logbook |
| Hypothesis | What you expect, written before measuring |
| Hyperparameter | A setting you choose before training |
| Tuning | The search for the best hyperparameters |
| Grid search | Trying all the combinations of some fixed values |
| Random search | Trying combinations chosen at random |
| Logarithmic scale | A scale where each step multiplies instead of adding |
| Winner's curse | The best of many looks better than it is |
| Paired comparison | Looking at the difference on the same splits of the data |
| Successive halving | Giving more resources only to those doing better |
| Alias | A movable label that points to the version in use |

## Exercise: Is B really better than A?

- **`sign_flip_p`** answers the question "could this difference be chance?". If A and B were equal, each difference could have had the opposite sign with the same probability. Try **all** the combinations of signs and count in how many the average, ignoring its sign, is at least as large as the observed one. *Hint: `itertools.product([1, -1], repeat=n)`. Leave a tolerance of `1e-12` for rounding.*
- **`compare`** compares two experiments on the **same** splits and gives a verdict: `"better"`, `"worse"` or `"indistinguishable"`. Use only the splits present in both; with fewer than two raise a `ValueError`. *Hint: with 4 splits the smallest possible p-value is 2/16 = 0.125, so the verdict will always be "indistinguishable". It is not a mistake: 4 splits are not enough.*
- **`flatten`** turns a nested configuration into a single row, `{"model.depth": 3}`, so that it can be searched and sorted. *Hint: the function can call itself, passing the prefix.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 43
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Two models on four splits: 80, 85, 78, 90 and 82, 86, 80, 91. Compute the differences. Is the second better? *Hint: 2, 1, 2, 1. All positive, even if the scores swing by twelve points.*
2. **A useful query.** Write the query that shows, for each model, the average and the number of runs of the hypothesis "boosting beats the forest". *Hint: `AVG(score)`, `COUNT(*)` and `GROUP BY model`.*
3. **How much size matters.** Repeat step 5 with a validation set of 5,000 examples instead of 500. How much does luck shrink? *Hint: the swing is divided by the square root of ten, about 3.2.*
4. **On equal terms.** Tune the forest too with 25 random tries on `max_features` and `min_samples_leaf`, then repeat the comparison. *Hint: use the same `track` function with a new hypothesis.*

**Done when** you open the logbook after a week and, reading only that, can say which three ideas worked, which did not and how to repeat the best one.

## Check your understanding

**1. You tried 200 settings and the best scores 91.8% on validation. What can you say?**

- **A.** That on new data it will score 91.8%
- **B.** That on new data it will probably do worse: it won partly by luck
- **C.** That you need another 200 tries

<details>
<summary>Answer</summary>

**B.** In the lesson 200 identical settings, all worth 88%, produce a winner at 91.8%. It is just chance.

</details>

**2. Why do you search the learning rate on a logarithmic scale?**

- **A.** Because ratios matter: from 0.001 to 0.01 is the same distance as from 0.1 to 1
- **B.** Because logarithms are faster
- **C.** Because it must be negative

<details>
<summary>Answer</summary>

**A.** Choosing at random between 0 and 1 on a normal scale, only 1% of the tries would fall below 0.01.

</details>

**3. Two models on the same ten splits: A scores 87.1% ± 0.9, B 85.9% ± 0.9. The bars almost touch. What do you look at?**

- **A.** Nothing, they are equal
- **B.** Only the average
- **C.** The difference split by split

<details>
<summary>Answer</summary>

**C.** The hard splits are hard for both. Looking at the difference, this shared swing disappears.

</details>

**4. You have two settings, but mostly one matters. With nine tries, why does random search often beat the grid?**

- **A.** Because the grid is forbidden
- **B.** Because it tries nine different values of the one that matters, instead of three
- **C.** Because it is faster to compute

<details>
<summary>Answer</summary>

**B.** In a 3 by 3 grid each value of the important setting is tried three times, wasting two thirds of the work.

</details>

**5. What do you write in the logbook first, before launching an experiment?**

- **A.** The hypothesis: what you expect and why
- **B.** The result
- **C.** The file name

<details>
<summary>Answer</summary>

**A.** Written first, it stops you from telling yourself afterwards a story that fits any number.

</details>

## Go deeper

- [MLflow: Tracking Quickstart](https://mlflow.org/docs/latest/ml/tracking/quickstart/)
- [Optuna: efficient optimization algorithms](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html)
- [Google: Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)

---

[← 42. Training pipelines: from a notebook to a reliable process](../42-ml-pipelines/README.md) &nbsp;·&nbsp; [44. Docker and CI/CD: releasing without breaking things →](../44-docker-cicd/README.md)
