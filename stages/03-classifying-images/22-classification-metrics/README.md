[Computer Vision Engineer from scratch](../../../README.md) / [Classifying images](../README.md)

# Precision, recall and the other metrics

A model with 98% accuracy can be useless. You learn to read the four possible outcomes, to choose the right metric for the problem and to find the groups the average hides.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/22-classification-metrics/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/classification-metrics)

## Why you need it

In a factory a camera checks the parts running on the belt. Two in a hundred are broken. A company offers you a model with **98% accuracy**. Is it a deal?

Try writing a competing model yourself: `return "good"`. One line, no camera. It is only wrong on the two broken parts, so it has 98% accuracy as well. And it does not find a single one.

The problem is not the model, it is the question. Accuracy asks "how many answers are right?" and treats all mistakes the same way. You want to know something else. How many broken parts slip through? How often do I stop the belt for nothing?

A **metric** is the number with which you judge a model. Choosing it is an important decision, because from then on the whole team will work to push it up. If it is the wrong one, they will spend months improving something useless.

In this lesson you will learn:

- to count the four possible outcomes;
- to read precision, recall, F1, ROC AUC and average precision;
- to understand which one to use and which not;
- to look for the groups where the model does badly without the average saying so.

## How it works

### Four outcomes, not two

We call **positive** what we are looking for: here a broken part. It does not mean "nice", it means "found what I was looking for". For each part one of four things can happen:

![The four possible outcomes](figures/matrix.en.svg)

*This table is called the **confusion matrix**. The two green boxes are right answers, the other two are different mistakes.*

- **TP**, *true positive*: it was broken and you flagged it.
- **FP**, *false positive*: it was good and you flagged it. A false alarm.
- **FN**, *false negative*: it was broken and you did not see it. It slipped through.
- **TN**, *true negative*: it was good and you let it pass.

The trick to remember them: the second word is what the model said, the first says whether it was right.

### Precision and recall

From these four numbers come the two most useful questions:

$$
\text{precision} = \frac{TP}{TP + FP}
\qquad
\text{recall} = \frac{TP}{TP + FN}
$$

**Precision** looks at the flagged parts: how many were really broken? **Recall** looks at the broken parts: how many did I find?

In the table: precision $= 2/(2+2) = 50\%$, recall $= 2/(2+1) \approx 67\%$. One flag in two is a false alarm, and one broken part in three reaches the customer.

Which one matters more? It depends on which mistake hurts more:

| Problem | Mistake that hurts | What you look at |
|---|---|---|
| Looking for a tumour in a first exam | Missing it | Recall |
| Blocking an account for fraud | Blocking an honest customer | Precision |
| Spam filter | Throwing away an important email | Precision |
| Faulty brakes in a factory | Letting them out | Recall |

### The two pull in opposite directions

The model does not answer "broken" or "good", it gives a score. You are the one who sets the **threshold**.

![The scores of good and broken parts, with the threshold](figures/scores.en.svg)

*The two hills overlap: wherever you put the threshold, some mistakes remain.*

Move it to the left: you find more broken parts, but false alarms go up. Move it to the right: the opposite happens.

![Precision and recall as the threshold changes](figures/sweep.en.svg)

*You cannot have both high. You can only choose where to stand, or build a better model.*

That is why saying "precision is 90%" means nothing on its own: at which recall?

### F1: a single number

Sometimes you need a single number, for example to rank twenty models. The **F1** combines the two:

$$
F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
$$

It is a **harmonic mean**, which punishes imbalance. With precision 100% and recall 2% the normal average would be 51%, F1 is about 4%. The limit: it gives the two mistakes the same weight, and in real life they hardly ever cost the same. If you know the costs of the two mistakes use them: multiply each kind of mistake by its cost, add up and choose the threshold that costs least.

### Judging the model without choosing the threshold

Do you want to know whether the scores are good, whatever the threshold will be? The **ROC curve** tries them all. For each threshold it marks a point: vertically the recall, horizontally the percentage of good parts flagged by mistake.

![The ROC curve and the area under the curve](figures/roc.en.svg)

*The closer the curve gets to the top left corner, the better. The diagonal is guessing at random.*

The area under the curve is called **ROC AUC** (*area under the curve*) and has a very simple meaning. Take a broken part and a good one at random:

$$
\text{ROC AUC} = P(\text{score of the broken one} > \text{score of the good one})
$$

It is 0.5 if the model guesses at random, 1 if it always puts the broken ones first. So it measures the **order**, not the values: if you double all the scores it does not change.

### When the ROC AUC misleads

The ROC AUC does not know how rare broken parts are. With a model that flags 16% of the good parts by mistake:

- if there are 500 broken and 500 good parts, false alarms are 80;
- if there are 1 broken and 999 good parts, false alarms are 160. To find **one** part you check 161.

Recall is the same, and so is the ROC AUC. Precision collapses. For rare classes it is better to look at the **precision-recall** curve, and to sum it up with the **average precision**: the average of the precision each time you find a real case, going down the list from the most suspicious.

![The precision-recall curve with three shares of broken parts](figures/rarity.en.svg)

*The model is identical. Only the number of broken parts on the belt changes.*

A useful reference: guessing at random gives a ROC AUC of 0.5, but an average precision equal to the **percentage of positives**. An average precision of 0.28 with 1% positives is 28 times better than chance.

### The average hides groups

One last danger. If 10% of the parts come from a new supplier and there the model sees almost nothing, the total barely drops.

![Recall by supplier](figures/groups.en.svg)

*The total looks acceptable. For those who buy the new supplier's parts it is not at all.*

That is why next to the main metric you keep a **guardrail metric**: for example the worst recall among the important groups. The first must go up, the second must not go down.

## Build it

### Step 1: counting on twelve parts

Two lists: the truth and what the camera says. The symbol `&` means "and": it is true only where both conditions are true.

```python
import numpy as np

broken = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0])    # the truth, for twelve parts
flagged = np.array([1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0])   # what the camera says

TP = ((flagged == 1) & (broken == 1)).sum()                # caught
FP = ((flagged == 1) & (broken == 0)).sum()                # false alarm
FN = ((flagged == 0) & (broken == 1)).sum()                # missed
TN = ((flagged == 0) & (broken == 0)).sum()                # rightly ignored
print(f"TP {TP}  FP {FP}  FN {FN}  TN {TN}")
precision, recall = TP / (TP + FP), TP / (TP + FN)
print(f"accuracy {(TP + TN) / 12:.2f}  precision {precision:.2f}  recall {recall:.2f}  "
      f"F1 {2 * precision * recall / (precision + recall):.2f}")
```
```text
TP 2  FP 2  FN 1  TN 7
accuracy 0.75  precision 0.50  recall 0.67  F1 0.57
```

With twelve parts you can check by eye. Accuracy is 75%, but half of the flags are wrong.

### Step 2: a day in the factory

A hundred thousand parts, 2% broken. The camera gives each part a score: around 0 if it is good, around 2 if it is broken, with a lot of noise. We try four thresholds.

```python
rng = np.random.default_rng(0)

def factory(n, share):                                     # parts, and the camera's score
    y = (rng.random(n) < share).astype(int)
    return y, rng.normal(size=n) + 2 * y                   # broken parts score higher on average

def at(y, s, threshold):
    f = s >= threshold
    return (f & (y == 1)).sum() / max(f.sum(), 1), (f & (y == 1)).sum() / y.sum()

y, s = factory(100_000, 0.02)
print(f"'never broken' has an accuracy of {1 - y.mean():.1%}")
print("threshold  precision  recall  flagged")
for t in (0, 1, 2, 3):
    p, r = at(y, s, t)
    print(f"{t:9d}  {p:9.2f}  {r:6.2f}  {(s >= t).mean():7.1%}")
```
```text
'never broken' has an accuracy of 98.1%
threshold  precision  recall  flagged
        0       0.04    0.98    51.2%
        1       0.09    0.83    17.3%
        2       0.29    0.48     3.2%
        3       0.71    0.17     0.5%
```

The first line reminds you that always saying "good" is worth 98.1%. Then read the table from top to bottom: recall falls from 98% to 17%, precision rises from 4% to 71%. The last column is the **work** to be done: with threshold 0 half of the production must be checked by hand.

No row is "the right one". If a check costs 10 cents and a broken part shipped costs 200 euros, the choice will be very different from the opposite case.

### Step 3: what the ROC AUC really measures

We compute it in two ways. The first follows the definition: 100,000 broken-good pairs drawn at random, and we count how often the broken one wins. The second uses the **positions in the ranking** (*ranks*): it is the same count, but exact and fast.

```python
def roc_auc(y, s):
    rank = np.empty(len(s))
    rank[s.argsort()] = np.arange(1, len(s) + 1)           # 1 for the lowest score
    pos = y.sum()
    neg = len(y) - pos
    return (rank[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)

a, b = rng.choice(s[y == 1], 100_000), rng.choice(s[y == 0], 100_000)
print(f"broken part above good part: {(a > b).mean():.3f} of the pairs")
print(f"ROC AUC with the ranks:      {roc_auc(y, s):.3f}")
```
```text
broken part above good part: 0.917 of the pairs
ROC AUC with the ranks:      0.919
```

0.917 and 0.919: the same thing. When someone tells you "AUC 0.92" you can now translate it: *92 times out of 100 the broken part has a higher score than the good one*.

The formula with ranks: add up the positions of the broken parts and subtract the lowest possible value, the one they would have if they were all at the bottom. Then divide by the number of pairs.

### Step 4: the same model, fewer and fewer broken parts

```python
def average_precision(y, s):
    y = y[s.argsort()[::-1]]                               # from the most suspicious down
    precision = y.cumsum() / np.arange(1, len(y) + 1)
    return precision[y == 1].mean()                        # precision each time we find one

print("broken   ROC AUC   average precision   precision at threshold 1")
for share in (0.5, 0.1, 0.01, 0.001):
    y2, s2 = factory(200_000, share)
    print(f"{share:6.1%}  {roc_auc(y2, s2):8.3f}  {average_precision(y2, s2):18.3f}"
          f"  {at(y2, s2, 1)[0]:25.3f}")
```
```text
broken   ROC AUC   average precision   precision at threshold 1
 50.0%     0.921               0.922                      0.841
 10.0%     0.921               0.665                      0.374
  1.0%     0.917               0.281                      0.051
  0.1%     0.920               0.074                      0.005
```

The second column does not move: always 0.92. The last one goes from 84% to **0.5%**. With one broken part in a thousand, 995 flags in a thousand are false alarms. Whoever writes "AUC 0.92" in a presentation may never tell you this part.

It often goes like this: you try the model on balanced data, half and half, because they are easy to collect. Then in production the rare cases are really rare.

### Step 5: counting what you can check

In a factory nobody talks about thresholds. They say: "We have one person who can look at 500 parts a day, which ones do we give them?". The answer is *the 500 most suspicious*. **Precision at k** measures how many of these are really broken.

```python
order = s.argsort()[::-1]
for k in (100, 500, 1000, 5000):                           # parts an inspector can look at in a day
    found = y[order[:k]].sum()
    print(f"check {k:4d} parts: {found:4d} are broken ({found / k:.0%}), "
          f"{found / y.sum():.0%} of all the broken ones")
```
```text
check  100 parts:   90 are broken (90%), 5% of all the broken ones
check  500 parts:  353 are broken (71%), 18% of all the broken ones
check 1000 parts:  548 are broken (55%), 28% of all the broken ones
check 5000 parts: 1130 are broken (23%), 58% of all the broken ones
```

With 500 checks you find 353 broken parts, 18% of the total. Checking ten times as many finds just over three times as many. These are numbers you can take to a meeting: whoever decides can choose how many people to put on checking.

### Step 6: the group the average hides

```python
small = rng.random(len(y)) < 0.1                           # one part in ten has a new supplier
s3 = s - 1.5 * (small & (y == 1))                          # the camera hardly sees its defects
for name, rows in {"all": slice(None), "old supplier": ~small, "new supplier": small}.items():
    p, r = at(y[rows], s3[rows], 1)
    print(f"{name:12s} parts {len(y[rows]):6d}  recall {r:.2f}")
```
```text
all          parts 100000  recall 0.77
old supplier parts  90143  recall 0.84
new supplier parts   9857  recall 0.26
```

Overall recall is 77%. On nine parts in ten it is 84%, on the tenth it is 26%. From the total alone you would never have found out. Notice the number of parts next to each row as well: always write it, because a recall computed on 12 cases means nothing.

### Step 7: more than two classes

Good, scratched, cracked. The confusion matrix becomes 3 by 3: each row is the truth, each column the answer. `np.add.at` adds 1 in the right box for each part.

```python
truth = np.repeat([0, 1, 2], [900, 80, 20])                # good, scratched, cracked
guess = truth.copy()
guess[truth == 1] = rng.choice([0, 1], 80, p=[0.3, 0.7])
guess[truth == 2] = rng.choice([0, 1, 2], 20, p=[0.5, 0.25, 0.25])
table = np.zeros((3, 3), int)
np.add.at(table, (truth, guess), 1)                        # rows: the truth, columns: the answer
print(table)
recalls = np.diag(table) / table.sum(1)
print("recall of each class", recalls.round(2))
print(f"accuracy {np.diag(table).sum() / 1000:.3f}, macro recall {recalls.mean():.3f}")
```
```text
[[900   0   0]
 [ 26  54   0]
 [  8   5   7]]
recall of each class [1.   0.68 0.35]
accuracy 0.961, macro recall 0.675
```

Accuracy is 96%. Yet look at the last row of the matrix: out of 20 cracked parts, 8 are declared good and only 7 recognised.

**Macro recall** computes the recall of each class and then averages them, giving each the same weight: 67.5%. It is much stricter, and here much more honest. The **micro** version counts all the parts together, and is the same as accuracy.

Run it: `python learn.py run 22`.

## In production

### With scikit-learn

Everything you built already exists. `classification_report` prints precision, recall and F1 of each class, with the number of examples.

```python
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve, roc_auc_score)

print(confusion_matrix(y_test, score >= threshold))
print(classification_report(y_test, score >= threshold, target_names=["good", "broken"]))
print("ROC AUC", roc_auc_score(y_test, score))
print("average precision", average_precision_score(y_test, score), "random:", y_test.mean())

precision, recall, thresholds = precision_recall_curve(y_test, score)
enough = precision[:-1] >= 0.60                      # the inspectors ask for at least 60%
print("best recall:", recall[:-1][enough].max())
```

The last lines answer the most common question in a company: *with at least 60% precision, how many do you find?* It is often the best metric, because one constraint is set by the people doing the job and the other number is yours to improve.

### Choosing the metric: four questions

Answer in writing, before training anything:

1. **Which decision does the model take?** Stopping the belt, sending an email, putting a case in a queue.
2. **What do the two mistakes cost?** Even just "the second costs about ten times the first".
3. **What result do you get today, without a model?** A simple rule or a person. That is the opponent to beat.
4. **From which value on is the model useful?** If you do not decide it first, any number will look good.

| Situation | Main metric |
|---|---|
| You know the costs | Average cost per case |
| There is a fixed number of checks a day | Precision at k |
| One constraint is clear | Recall at fixed precision, or the other way round |
| Comparing models, rare class | Average precision |
| Comparing models, similar classes | ROC AUC |
| Many classes, all important | Macro recall or macro F1 |

### Always add the uncertainty

"Recall 84%" on 50 broken parts can be 72% or 93%. You compute it with the **bootstrap** you saw in the statistics lesson: resample the test set with replacement a thousand times, recompute the metric and see in which interval 95% of the results fall. The exercise in the repo has you write exactly this.

### After the release

In production the percentage of broken parts changes: a faulty batch, a new machine. Recall can stay the same while precision collapses. Recompute everything on recent data, at least once a month, and write next to each number the period it refers to.

## Where it breaks

**You only report accuracy.** With a rare class it says little more than how rare the class is. Always put next to it the score of answering the most frequent class every time.

**You compare two models at threshold 0.5.** Maybe one simply gives lower scores. Compare the curves, or fix the recall and look at the precision.

**You confuse the rate of false alarms with their share.** "It only flags 5% of the good ones by mistake" sounds small. If there are 98,000 good ones, that is 4,900 useless alarms.

**You do not say which average you are using.** Macro F1 0.60 and micro F1 0.95 can describe the same model. Always write which of the two.

**You expect more than the labels allow.** If two experts agree in 92% of the cases, a model at 97% is learning the habits of whoever labelled, not the truth. Measure the agreement between people: it is your ceiling.

**You let the metric become the goal.** A customer service that optimises "closed conversations" will close them in a hurry. Keep the guardrail metric and read twenty real cases every week, one by one.

## Key terms

| Term | What it means |
|---|---|
| Positive | The case you are looking for, good or bad |
| Confusion matrix | The table that counts each combination of truth and answer |
| Precision | Among the flagged cases, how many are real |
| Recall | Among the real cases, how many you found |
| F1 | Harmonic mean of precision and recall |
| Threshold | The score from which you flag |
| ROC curve | Recall and false alarms for all possible thresholds |
| ROC AUC | Probability that a positive scores higher than a negative |
| Average precision | Average of the precision going down the list from the most suspicious |
| Precision at k | Precision on the k most suspicious cases |
| Guardrail metric | A number that must not get worse while you improve the main one |
| Macro average | Average over the classes, all with the same weight |
| Micro average | A single count over all the examples |

## Exercise: The recall you can afford, with its margin

- **`recall_at_precision`** answers the most common question in a company: *with at least this precision, how many real cases do I find?* It tries all the possible thresholds and returns the highest recall together with the threshold. Watch out for ties: two rows with the same score are flagged together or not at all. *Hint: sort from the highest score to the lowest and use `cumsum` to count the cases found.*
- **`bootstrap_interval`** says how much a metric can swing. Resample the rows with replacement, recompute the metric, repeat a thousand times and take the interval that contains the central 95% of the results. *Hint: `rng.integers(0, n, n)` to resample, `np.percentile` at the end. If a sample contains a single class, skip it.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 22
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A spam filter flags 50 emails: 45 are spam. There were 60 spam emails in all. Compute precision, recall and F1. *Hint: TP is 45, FP is 5, FN is 15.*
2. **Cost decides.** In step 2 a check costs 0.10 euros and a broken part shipped 20 euros. Compute the total cost for 30 thresholds between −1 and 4 and find the best. *Hint: you check all the flagged parts, true and false.*
3. **A second model.** Create another camera with scores shifted by 2.3 instead of 2 and compare the two at a fixed recall of 80%. How much does precision rise? *Hint: the threshold that gives 80% recall is the 0.2 quantile of the scores of the broken parts.*
4. **How many cases do you need?** In step 6 take only 1,000 parts instead of 100,000 and repeat ten times. How much does the recall of the new supplier swing? *Hint: count how many broken parts of that supplier there are in each trial.*

**Done when** for three products you know (spam filter, diagnosis, recommendations) you have chosen a main metric and a guardrail, and for each you can describe a model that improves the first but makes the product worse.

## Check your understanding

**1. In a factory 2 parts in 100 are broken. A model has 98% accuracy. Is it good?**

- **A.** Yes, it is hardly ever wrong
- **B.** You cannot tell: answering "good" every time also gives 98%
- **C.** No, 98% is never enough

<details>
<summary>Answer</summary>

**B.** With a rare class accuracy rewards those who ignore it. You need precision and recall.

</details>

**2. Out of 100 flagged parts, 30 are really broken. What do you know?**

- **A.** Precision is 30%
- **B.** Recall is 30%
- **C.** Accuracy is 30%

<details>
<summary>Answer</summary>

**A.** Precision looks at the flagged ones. For recall you would need to know how many broken parts there were in all.

</details>

**3. You lower the threshold. What certainly happens to recall?**

- **A.** It falls
- **B.** It doubles
- **C.** It rises or stays the same

<details>
<summary>Answer</summary>

**C.** By flagging more you cannot lose broken parts you used to find. The price is usually paid in precision.

</details>

**4. The ROC AUC is 0.92 both with 50% broken parts and with 0.1%. Why can it be misleading?**

- **A.** Because it ignores how rare the class is: at 0.1% almost every flag is false
- **B.** Because it is computed wrongly
- **C.** Because it grows with the number of examples

<details>
<summary>Answer</summary>

**A.** The ROC AUC only measures whether broken parts score higher than good ones. In our example precision goes from 84% to 0.5% while the AUC does not move.

</details>

**5. Overall recall is 77%, but on the new supplier's parts it is 26%. What do you do?**

- **A.** Nothing, the average is what counts
- **B.** Add recall by supplier to the numbers to check before every release
- **C.** Remove the new supplier from the test set

<details>
<summary>Answer</summary>

**B.** The group is small, so the average hardly sees it. A guardrail metric makes it visible.

</details>

## Go deeper

- [scikit-learn: Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [MLU-Explain: Precision and recall](https://mlu-explain.github.io/precision-recall/)
- [The Precision-Recall Plot Is More Informative than the ROC Plot](https://doi.org/10.1371/journal.pone.0118432)

---

[← 21. Splitting data and avoiding leakage](../21-data-splits-leakage/README.md) &nbsp;·&nbsp; [23. Data for computer vision: collecting, labelling, checking →](../../04-detection-segmentation-and-tracking/23-vision-data/README.md)
