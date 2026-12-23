[Computer Vision Engineer from scratch](../../../README.md) / [In the field](../README.md)

# Drift: noticing the world has changed

Watching inputs, outputs and performance before users notice.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/27-drift-monitoring/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/drift-monitoring)

## Why you need it

Ordinary software stays as it is until you change it. A model decays on its own, because it learnt a world that keeps moving: prices, habits, a dirty camera lens, a supplier changing format. The trouble is that true labels arrive weeks later, or never.

## How it works

Separate three phenomena:

- **Inputs change** (*data drift*): younger customers, darker photos. The model may cope.
- **Prevalence changes**: more fraud than usual. The threshold or calibration needs review.
- **The relationship changes** (*concept drift*): the same behaviour now means something else. You must retrain.

Without labels you watch inputs and the distribution of predictions. A common measure is **PSI**: it bins values and compares proportions. Rule of thumb: below 0.1 stable, above 0.25 investigate. For images and text do the same on embeddings, or train a classifier to tell old data from new: if it succeeds, they differ.

## Build it

PSI and a domain classifier, on three scenarios. The third is sneaky: each feature on its own looks identical.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

def psi(ref, new, bins=10):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1])
    p = np.bincount(np.digitize(ref, edges), minlength=bins) / len(ref)
    q = np.bincount(np.digitize(new, edges), minlength=bins) / len(new)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return ((q - p) * np.log(q / p)).sum()

def domain_auc(ref, new):
    """Can a model tell old from new? 0.5 = no. Catches changes in how features combine."""
    X = np.vstack([ref, new]); y = np.r_[np.zeros(len(ref)), np.ones(len(new))]
    p = cross_val_predict(HistGradientBoostingClassifier(random_state=0), X, y, cv=3, method="predict_proba")
    return roc_auc_score(y, p[:, 1])

def correlated(n, rho):
    a = rng.normal(size=n)
    return np.c_[a, rho * a + np.sqrt(1 - rho ** 2) * rng.normal(size=n)]

ref = correlated(3000, 0.9)
scenarios = {"same world": correlated(3000, 0.9),
             "one feature moved": correlated(3000, 0.9) + [0.8, 0],
             "relation broken": correlated(3000, -0.9)}
for name, new in scenarios.items():
    vals = [psi(ref[:, j], new[:, j]) for j in range(2)]
    print(f"{name:18s} PSI {vals[0]:.2f} {vals[1]:.2f}   domain classifier AUC {domain_auc(ref, new):.2f}")
```

Run it: `python learn.py run 27`. On a laptop CPU it prints (times will differ):

```text
same world         PSI 0.01 0.01   domain classifier AUC 0.49
one feature moved  PSI 0.68 0.00   domain classifier AUC 0.90
relation broken    PSI 0.00 0.00   domain classifier AUC 0.94
```

## In production

Order checks by cost: data quality first (missing values, units, volumes), which explains most false alarms; then predictions; then inputs, prioritising the most important features. Label a small random sample every week: it is the only true measure. Automatic retraining is fine only when an evaluation can say no.

## Where it breaks

- **Alerts for every feature.** With 200 columns something always moves. Group and weight by importance.
- **Wrong reference.** Comparing December with July reports Christmas. Compare with the same period last year too.
- **Retraining on data contaminated** by the previous model's decisions.

## Exercise: Alarms people will not mute

With 200 features and a 5% test, ten alarms go off every day for nothing. Write the statistic, correct for the number of features, and ring only when the drift is large **and** lasts.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 27
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Take a dated dataset and simulate six months of production with a model trained only on the first period. **Done when** your system flags the problem before the real metric falls by more than 5% and you have counted its false alarms.

## Check your understanding

**1. The input distribution changed. Has the model got worse?**

- **A.** Yes, certainly
- **B.** No, never
- **C.** Maybe: check with labels

<details>
<summary>Answer</summary>

**C.** The change may involve a barely used feature, or a region where the model does well.

</details>

**2. With 10 million rows nearly every statistical test reports drift. What do you use?**

- **A.** A measure of how large the change is
- **B.** A smaller p-value
- **C.** Fewer features

<details>
<summary>Answer</summary>

**A.** With lots of data even an irrelevant difference is significant.

</details>

## Go deeper

- [Evidently: open source ML monitoring](https://docs.evidentlyai.com/)
- [Failing Loudly: Detecting Dataset Shift](https://arxiv.org/abs/1810.11953)

---

[← 26. Real-time video pipelines](../26-video-pipelines/README.md) &nbsp;·&nbsp; [Back to the course →](../../../README.md)
