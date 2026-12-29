[Computer Vision Engineer from scratch](../../../README.md) / [Neural networks from scratch](../README.md)

# Statistics: telling a real result from luck

Mean and median, spread, correlation, confidence intervals. And the question you will always ask: is the new model really better, or was it lucky?

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/10-statistics-for-ml/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/statistics-for-ml)

## Why you need it

You changed your chatbot's prompt. Before, it answered 239 test questions out of 300 correctly, now 245. That is 79.7% against 81.7%: two points more. **Do you ship it?**

It depends. If you repeated the test with another 300 questions, the result might flip. Maybe the new prompt really is better. Maybe it is identical, and just happened to meet questions that suited it a little more. The number alone does not say.

People who build artificial intelligence systems face this question every week: a new model, a different prompt, a cheaper version. Getting it wrong one way means throwing away a real improvement. Getting it wrong the other way means chasing noise, and after six months of "improvements" finding yourself back where you started.

**Statistics** is the set of tools for reasoning in these cases: describing many numbers with a few, and understanding **how far you can trust** what you measured. In this lesson you will learn:

- to summarise data without being fooled by the mean;
- to measure how spread out they are;
- to tell whether two things are linked, and what you *cannot* conclude when they are;
- to compute a **confidence interval**, that is to say "between 80 and 90" instead of "85";
- to compare two models honestly.

At the end you will come back to the two prompts and know what to answer. You need the lesson on probability, especially the mean, the standard deviation and the bell curve.

## How it works

### Mean and median

Seven people work in a small company. Six earn between 1,400 and 1,800 euros a month, the owner 9,000. The **mean** salary is 2,643 euros:

$$
\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i = \frac{1400 + 1500 + \dots + 9000}{7} \approx 2643
$$

$\bar{x}$ is read "x bar" and is the symbol for the mean computed from data. The sum is right, but the number is misleading: nobody in that company earns anything like it.

The **median** works differently. Put the values in order and take the one in the middle: half are smaller, half larger. Here it is 1,600 euros, a salary that really exists.

![Salaries with their mean and median](figures/mean-median.en.svg)

*A single very high salary drags the mean to the right. The median does not notice.*

A value very far from all the others is called an **outlier**. The mean is affected by it, the median is not. As a rule of thumb, always compute both: if they are close the data are fairly symmetric, if they are far apart go and see why.

The median is a special case of a **percentile**. The 95th percentile is the value below which 95% of the data lie. It is widely used for response times: "the 95th percentile is 3 seconds" means that 95 requests out of 100 finish within 3 seconds. Here the mean would hide exactly the users who wait the longest.

### How spread out the data are

Two couriers deliver in 25 minutes on average. The first always takes between 24 and 26, the second sometimes 10 and sometimes 45. If you are waiting at home, you certainly feel the difference.

![Two couriers with the same mean](figures/spread.en.svg)

*Same mean (the orange line), very different spread (the band, one standard deviation wide on each side).*

The measure is the **standard deviation**, which you met in the lesson on probability. When you compute it from data, the formula is:

$$
s = \sqrt{\frac{1}{n - 1}\sum_{i=1}^{n} (x_i - \bar{x})^2}
$$

Why divide by $n - 1$ rather than $n$? Because the mean $\bar{x}$ is computed from the same data, so it is always a little closer to them than the true mean of all possible deliveries. The distances come out slightly too small, and dividing by a smaller number makes up for it. With a lot of data the difference is negligible.

Once you have the mean and standard deviation you can **standardise**, that is express each value as "how many standard deviations above or below the mean":

$$
z = \frac{x - \bar{x}}{s}
$$

This makes different quantities comparable, such as age in years and income in euros. It is the solution to a problem you met in the first lesson, when a column of large numbers dominated the distances.

### Two quantities together: correlation

Do people who study more get higher grades? To answer, draw one point per student, with hours on the horizontal axis and the grade on the vertical one. If the points fall along a rising line, there is a link. The **correlation coefficient** $r$ sums it up in a number between −1 and 1:

$$
r = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_i (x_i - \bar{x})^2}\ \sqrt{\sum_i (y_i - \bar{y})^2}}
$$

It looks complicated, but you already know it: subtract the mean from the two vectors, take the dot product and divide by the two norms. It is the **cosine similarity** of the first lesson, applied to data with the mean removed.

- $r$ close to 1: when one goes up, so does the other;
- $r$ close to −1: when one goes up, the other goes down;
- $r$ close to 0: no *straight-line* link.

![Three pairs of quantities with their correlation](figures/correlation.en.svg)

*On the left a strong link. In the middle no link. On the right a perfect link that correlation does not see.*

The third plot is a warning. $x^2$ depends completely on $x$, and yet $r = 0$, because the descent on the left and the climb on the right cancel out. Before trusting a number, look at the points.

Then there is the most famous trap. **Correlation does not mean causation.** In summer both ice cream sales and drownings go up. Ice cream drowns nobody: heat makes both grow. A correlation can come from a hidden third cause, or from plain chance. To show that A causes B you have to intervene: change A on purpose, at random, in half the cases, and see what happens to B. That is what an A/B test does.

### The sample and everything else

Your 300 test questions are not all the questions users will ask. They are a **sample**, a small group drawn from a much larger **population** that you cannot see in full. You care about the true accuracy, the one on the population. You can only measure the one on the sample.

The first condition is that the sample is **representative**. If you wrote all the questions yourself, they look like the way you write and not the way users do. No formula can fix a bad sample: ten thousand badly chosen questions are worse than a hundred well chosen ones.

Even with a perfect sample, though, chance remains. Imagine a model that answers exactly 80% of all possible questions correctly. Try it on 50 questions and sometimes it will get 43 right, sometimes 36. The measurement wobbles. By how much?

### The standard error

Let's run an experiment nobody can afford in real life: repeat the test 10,000 times, each time with different questions, and see how the results are distributed.

![Measurements concentrate as the test set grows](figures/sampling.en.svg)

*The same model, with a true accuracy of 80%, measured with test sets of three different sizes.*

With 50 questions you can get anything from 68% to 90%. With 1,000 almost all measurements fall between 77.5% and 82.5%. And the curves are bell-shaped. That is no coincidence: when you average many independent values, the result follows a normal distribution more and more closely, even if the single values do not follow it at all (here they are only "right" or "wrong"). This is the **central limit theorem**, the reason the bell shows up everywhere.

The standard deviation of these measurements is called the **standard error**, and you can compute it without repeating anything. For a mean and for a proportion $p$ it is:

$$
\text{SE} = \frac{s}{\sqrt{n}} \qquad\qquad \text{SE} = \sqrt{\frac{p\,(1 - p)}{n}}
$$

With $p = 0.8$ and $n = 200$ you get $\sqrt{0.16 / 200} \approx 0.028$, that is 2.8 percentage points.

Look at the square root, because it holds bad news: to **halve** the uncertainty you need **four times** as much data. To divide it by ten you need a hundred times as much.

### Confidence intervals

Instead of saying "accuracy is 85%", it is better to say "it is 85%, and the true value is plausibly between 80% and 90%". By the 68-95-99.7 rule, 95% of measurements fall within about two standard errors of the true value. So:

$$
\text{95\% interval} \approx p \pm 1.96 \cdot \text{SE}
$$

What does "95%" mean? If you repeated the whole experiment a hundred times, building an interval each time, about 95 of them would contain the true value. It is a guarantee about the **method**, not about a single interval: yours might be one of the five unlucky ones.

Keep these orders of magnitude in mind, for an accuracy around 80%:

| Questions in the test | Interval, roughly |
|--:|--:|
| 50 | ± 11 points |
| 200 | ± 5.5 points |
| 1,000 | ± 2.5 points |
| 5,000 | ± 1.1 points |

With 50 questions, anyone celebrating a 2-point improvement is celebrating chance.

### The bootstrap: an interval for anything

The formula works for means and proportions. What about the median, the 95th percentile, a metric you made up? There is a trick that almost always works, the **bootstrap**.

The idea is this. You cannot draw more samples from the population, but your sample resembles it. So draw new samples **from your sample**: 300 questions at random among your 300, *with repetition*. Some will come up two or three times, others never. Compute the metric, and repeat 10,000 times. At the end take the interval that holds the central 95% of the results, from the 2.5th to the 97.5th percentile.

It is five lines of code, there is no formula to remember, and it works for almost any metric you will use.

### Comparing two models

Back to the prompts. A is at 79.7%, B at 81.7%. Their intervals overlap a lot. You might say "we cannot know", but there is a better way to look at the same data.

The two models answered **the same questions**. Some are easy for everyone, others hard for everyone. If you look at who was right question by question, difficulty cancels out and only what you care about remains: the difference. For each question write +1 if only B is right, −1 if only A is right, 0 if the result is the same. Then compute the interval of this difference. It is called a **paired comparison**.

![The intervals of the two models and that of their difference](figures/comparison.en.svg)

*The interval of the difference is much narrower than those of the single models, but it still includes zero.*

The interval goes from about −0.3 to +4.3 points. **It contains zero**: the data are compatible with a 4-point improvement, but also with none at all. The honest answer is: "B looks better, but with 300 questions I cannot be sure. I need more".

### The p-value, explained by swapping labels

There is a second way to ask the same question. Suppose the two prompts are identical and the difference is pure chance. Then for each question I could swap the labels "A" and "B" by flipping a coin, and nothing important would change. I do it 10,000 times and see how often I get, by chance, a difference at least as large as the one observed.

![The differences you get by swapping the models at random](figures/chance.en.svg)

*If the two prompts were equal, a difference of 2 points or more either way would happen about 15 times out of 100.*

That share is the **p-value**, here 0.15. It says how common data like yours would be **if there were no difference**. By convention, below 0.05 a result is called *statistically significant*. Two mistakes to avoid:

- the p-value is **not** the probability that the two models are equal;
- "significant" does **not** mean "important". With a million questions even a 0.1-point difference becomes significant, and perhaps nobody cares.

That is why it is better to look at the interval first: it tells you both whether there is a difference and how large it is.

## Build it

### Step 1: mean and median

`salaries[:-1]` takes every element except the last, the owner.

```python
import numpy as np
rng = np.random.default_rng(0)

salaries = np.array([1400, 1500, 1500, 1600, 1700, 1800, 9000])    # euros per month
print("mean", salaries.mean().round(0), "  median", np.median(salaries))
print("without the boss: mean", salaries[:-1].mean().round(0), "  median", np.median(salaries[:-1]))
```
```text
mean 2643.0   median 1600.0
without the boss: mean 1583.0   median 1550.0
```

Removing a single person lowers the mean by more than 1,000 euros. The median moves by 50.

### Step 2: spread and standardisation

`ddof=1` tells NumPy to divide by $n - 1$. Without it, it divides by $n$. In the second part we subtract the mean from the incomes and divide by the standard deviation.

```python
steady = np.array([24, 25, 26, 25, 25])                            # delivery times in minutes
erratic = np.array([10, 45, 15, 40, 15])
for name, times in {"steady": steady, "erratic": erratic}.items():
    print(f"{name:8s} mean {times.mean():.0f}, standard deviation {times.std(ddof=1):.1f}")

ages, incomes = np.array([25, 40, 55]), np.array([1500, 2800, 2300])
standardised = (incomes - incomes.mean()) / incomes.std()
print("incomes on a common scale:", standardised.round(2))
```
```text
steady   mean 25, standard deviation 0.7
erratic  mean 25, standard deviation 16.2
incomes on a common scale: [-1.31  1.12  0.19]
```

The mean is the same, the standard deviation goes from 0.7 to 16.2 minutes. You read the standardised incomes like this: the first is 1.31 standard deviations below the mean, the second 1.12 above.

### Step 3: correlation

We create fake data, so we already know the truth: the grade depends on hours of study plus some chance, shoe size has nothing to do with it. `np.corrcoef` returns a 2×2 table with every combination, and the one we want is at position `[0, 1]`.

```python
hours = rng.uniform(0, 10, 200)
grade = 4 + 0.5 * hours + rng.normal(0, 0.8, 200)
shoes = rng.normal(41, 2, 200)
print("hours and grade:", np.corrcoef(hours, grade)[0, 1].round(2))
print("shoes and grade:", np.corrcoef(shoes, grade)[0, 1].round(2))

x = np.linspace(-3, 3, 200)
print("x and x squared:", abs(np.corrcoef(x, x ** 2)[0, 1].round(2)))
```
```text
hours and grade: 0.87
shoes and grade: 0.03
x and x squared: 0.0
```

Shoes give 0.03, not exactly zero: with real data chance always leaves a small trace.

### Step 4: how much a measurement wobbles

`rng.binomial(n, p)` counts how many right answers a model with accuracy $p$ gives on $n$ questions. We repeat it 10,000 times for each test set size. `np.quantile` computes percentiles.

```python
true_accuracy = 0.80
for n in (50, 200, 1000, 5000):
    measured = rng.binomial(n, true_accuracy, size=10_000) / n     # 10,000 test sets of size n
    low, high = np.quantile(measured, [0.025, 0.975])
    formula = np.sqrt(true_accuracy * (1 - true_accuracy) / n)
    print(f"n = {n:4d}: usually between {low:.3f} and {high:.3f}, "
          f"standard error {measured.std():.4f}, formula {formula:.4f}")
```
```text
n =   50: usually between 0.680 and 0.900, standard error 0.0567, formula 0.0566
n =  200: usually between 0.745 and 0.855, standard error 0.0286, formula 0.0283
n = 1000: usually between 0.775 and 0.824, standard error 0.0126, formula 0.0126
n = 5000: usually between 0.789 and 0.811, standard error 0.0056, formula 0.0057
```

The measured standard error matches the formula. From 50 to 200 questions is four times as many, and indeed the error halves: from 5.7 to 2.9 points.

### Step 5: the bootstrap

`rng.integers(0, n, size=(repeats, n))` creates 10,000 rows, and each row holds $n$ positions drawn at random, with repetition. `values[picks]` reads the values at those positions all at once, and the mean along axis 1 gives one result per repetition.

```python
def bootstrap_interval(values, repeats=10_000):
    n = len(values)
    picks = rng.integers(0, n, size=(repeats, n))                  # draw n rows, with repetition
    means = values[picks].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])

correct = rng.random(200) < 0.83                                   # one True or False per question
low, high = bootstrap_interval(correct)
print(f"accuracy {correct.mean():.3f}, 95% interval from {low:.3f} to {high:.3f}")
```
```text
accuracy 0.850, 95% interval from 0.800 to 0.900
```

The simulated model has a true accuracy of 83%. On these 200 questions it got 85%, and the interval from 80% to 90% contains the true value. Just saying "85%" would have been a little too optimistic.

### Step 6: comparing A and B

We simulate two models answering the same 300 questions, some harder than others. B often behaves like A, and is slightly better on average. Then we compute the interval of the difference, and the p-value by swapping labels: multiplying a question's difference by −1 is the same as swapping A and B on that question.

```python
n = 300
hard = rng.random(n)                                               # how hard each question is
a_right = rng.random(n) < 0.95 - 0.3 * hard                        # model A
b_right = np.where(rng.random(n) < 0.8, a_right, rng.random(n) < 0.98 - 0.15 * hard)   # model B
print(f"A {a_right.mean():.3f}   B {b_right.mean():.3f}")

difference = b_right.astype(float) - a_right                       # +1, 0 or -1 for each question
low, high = bootstrap_interval(difference)
print(f"B - A = {difference.mean():+.3f}, 95% interval from {low:+.3f} to {high:+.3f}")

flips = rng.choice([-1, 1], size=(10_000, n))                      # swap the two models at random
by_chance = (flips * difference).mean(axis=1)
print("p-value:", (np.abs(by_chance) >= abs(difference.mean())).mean())
```
```text
A 0.797   B 0.817
B - A = +0.020, 95% interval from -0.003 to +0.043
p-value: 0.1521
```

We know that B really is better, because we built it that way. The data, however, are not enough to prove it: the interval includes zero and the p-value is 0.15. That is why "not significant" does not mean "equal". It means **"I do not know yet"**.

### Step 7: the best of many is also the luckiest

Twenty models that answer at random, with probability 50%, on 200 yes/no questions. We take the best one, and repeat 2,000 times.

```python
best = [(rng.random((20, 200)) < 0.5).mean(axis=1).max() for _ in range(2000)]
print(f"20 models that guess at random: the best one scores {np.mean(best):.3f} on average")
```
```text
20 models that guess at random: the best one scores 0.566 on average
```

The "best" seems to have an accuracy of 56.6%, but it is guessing like all the others. The more attempts you make, the more inflated the winner is.

Run it: `python learn.py run 10`.

## In production

### How many questions do you need?

Before building a test, ask which difference you want to be able to see. To compare two models with accuracy $p$ around 80% on different questions, a rough estimate is:

$$
n \approx \frac{16\, p\,(1 - p)}{d^2}
$$

where $d$ is the difference you want to detect. For 5 points you need about 1,000 questions per model, for 2 points about 6,400. If the two models answer the same questions, a paired comparison needs far fewer.

### Reporting results honestly

A good line contains four things: the metric, the interval, the number of examples and the difference from the previous version. For example: *"accuracy 81.7% (interval 77–86%, 300 questions), +2.0 points over the current version (from −0.3 to +4.3)"*. Readers can decide for themselves whether to trust it.

### Keep choosing and measuring apart

If you try many prompts, use two groups of questions. Choose on the first, measure the winner on the second, once. It is the same principle as splitting validation set and test set, which you will meet when you train your first models.

### The model has its own variability too

An LLM with a temperature above zero can answer the same question differently. Then there are two sources of uncertainty: the questions and the draws. Let the model answer several times and, in the bootstrap, draw the *questions*, not the single answers: answers to the same question resemble each other, and treating them as independent makes the interval too narrow.

## Where it breaks

**You only look at the mean.** An average latency of 1 second can hide one user in twenty who waits 15. Always add the median and a high percentile.

**You compare two intervals by eye.** If the intervals of A and B overlap, you cannot conclude that they are equal. Compute the interval of the **difference**.

**You stop collecting data as soon as you like the result.** If you check the p-value every day and stop the first time it drops below 0.05, sooner or later it will, even between two identical models. Decide beforehand how many examples to collect.

**You read "not significant" as "there is no difference".** Often it only means there is little data. The interval makes it obvious: if it goes from −10 to +12 points, you have learned almost nothing.

**You take a correlation for a cause.** Users who use a certain feature stay longer, but maybe they use it because they were already the most interested. To find out you need an experiment.

**You count as independent data that are not.** A thousand sentences taken from three documents are not worth a thousand sentences from a thousand documents. In the bootstrap, draw whole documents.

## Key terms

| Term | What it means |
|---|---|
| Mean | The sum of the values divided by how many there are |
| Median | The value in the middle once they are in order |
| Outlier | A value very far from all the others |
| Percentile | The value below which a given percentage of the data lies |
| Standard deviation | How far values usually are from the mean |
| Standardise | Express a value in standard deviations from the mean |
| Correlation | How much two quantities move together along a line, from −1 to 1 |
| Sample | The data you have |
| Population | All possible cases, of which the sample is a small part |
| Standard error | How much a measurement would vary if repeated with other data |
| Central limit theorem | The mean of many independent values follows a normal distribution |
| Confidence interval | A range of plausible values for the true quantity |
| Bootstrap | Estimating uncertainty by drawing new samples from your own sample |
| Paired comparison | Comparing two models on the same examples, one by one |
| p-value | How common such a large difference would be if it were only chance |

## Exercise: An honest comparison between two models

Two models answered the same questions. For each one you have 1 if the answer is right and 0 if it is wrong. Here you build the tools to say which is better, and how sure you can be.

You need three functions. `bootstrap_interval` computes an interval for any metric: the mean, the median, a percentile. `paired_p_value` swaps the labels of the two models at random and counts how often the difference is at least as large as the one observed. `questions_needed` says how many questions it takes to get a narrow enough interval. The tests also check that the same seed always gives the same result.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 10
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Your own data.** Take twenty numbers from your life, such as your screen time over the last twenty days. Compute mean, median and standard deviation. Are the mean and the median close? *Hint: if they are not, look for an unusual day.*
2. **How much do you trust it?** A model answers 45 questions out of 50 correctly. Compute the 95% interval with the formula and with the bootstrap. *Hint: for the bootstrap, build an array with 45 ones and 5 zeros.*
3. **More questions needed.** Repeat step 6 with `n` equal to 1,000 and 3,000. From what size on does the interval of the difference stop including zero? *Hint: try different seeds too, because the answer changes.*
4. **An interval for the median.** Change `bootstrap_interval` so that it accepts any function, such as `np.median`, and use it on the 95th percentile of a list of response times. *Hint: pass the function as a parameter and call it with `axis=1`.*

**Done when** you can write one line reporting the comparison between A and B with its interval and number of questions, and you can say how many it would take to be sure of a 2-point difference.

## Check your understanding

**1. In a company the owner earns far more than everyone else. Which number best describes the typical salary?**

- **A.** The mean
- **B.** The median
- **C.** The sum

<details>
<summary>Answer</summary>

**B.** The median is the value in the middle, so a single huge salary does not move it. The mean goes up instead.

</details>

**2. Two variables have correlation 0. What can you conclude?**

- **A.** That there is no link between them
- **B.** That one causes the other
- **C.** Only that there is no straight-line link

<details>
<summary>Answer</summary>

**C.** x and x² have zero correlation over symmetric values, yet the second depends entirely on the first. Always look at the plot.

</details>

**3. You want to halve the uncertainty on an accuracy. How many examples do you need?**

- **A.** Twice as many
- **B.** Four times as many
- **C.** Ten more

<details>
<summary>Answer</summary>

**B.** The standard error is divided by the square root of n: to divide it by 2 you must multiply n by 4.

</details>

**4. The 95% interval of the difference between two models goes from −0.3 to +4.3 points. What do you tell your boss?**

- **A.** That the two models are identical
- **B.** That the new one is certainly better
- **C.** That the new one looks better, but more examples are needed to be sure

<details>
<summary>Answer</summary>

**C.** Zero is inside the interval, so no difference at all is still compatible with the data. That is not proof that they are equal.

</details>

**5. You try 20 prompts on the same test set and pick the best. Why is its score too optimistic?**

- **A.** Because by choosing the maximum you also choose the luckiest
- **B.** Because 20 prompts are too few
- **C.** Because prompts use tokens

<details>
<summary>Answer</summary>

**A.** Part of the score is luck, and picking the best rewards luck. Measure it again on examples you did not use for choosing.

</details>

## Go deeper

- [Think Stats, Allen Downey (free book)](https://allendowney.github.io/ThinkStats/)
- [StatQuest: Statistics fundamentals](https://www.youtube.com/playlist?list=PLblh5JKOoLUK0FLuzwntyYI10UQFUhsY9)
- [scipy.stats.bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)

---

[← 9. Probability: reasoning under uncertainty](../09-probability-for-ml/README.md) &nbsp;·&nbsp; [11. Entropy and cross-entropy: measuring surprise →](../11-entropy-cross-entropy/README.md)
