[Computer Vision Engineer from scratch](../../../README.md) / [Towards a senior role](../README.md)

# Reading a paper and redoing its experiment

Every week a method comes out that beats all the others. You learn to understand in five minutes whether you need it, to redo its experiment with ten seeds, to take it apart piece by piece and to find out how much is left in a fair comparison.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 160 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/54-reading-papers/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/reading-papers)

## Why you need it

On Monday someone on the team shares a paper: *"One line of code, +8 points with dirty labels. Let us put it in production."* Our labels are dirty. The paper is from a famous laboratory. The table is crystal clear.

On Friday, after a week of work, the points gained are zero.

Nobody lied. The paper used other data, a larger model, a longer training. And the baseline it compared itself with is not yours. **A result holds in the conditions in which it was measured**, and understanding which they are is a craft.

In senior roles you are asked for this craft all the time. Hundreds of papers come out every day: reading them all is impossible, ignoring them is risky. You must be able to say, quickly and with arguments:

- *it does not concern us*, after five minutes;
- *interesting, but I do not believe it yet*, after an hour;
- *I redid it on our data, here is how much is left*, after a few days.

In this lesson you go the whole way on a real paper, **mixup** from 2017, with an experiment that runs on your computer in two minutes. How it ends is instructive.

## How it works

### Three passes, not one

You do not read a paper from beginning to end. The idea, proposed by S. Keshav, is to go over it at most three times, each time with a different question.

![Three passes](figures/passes.en.svg)

**First pass.** Title, abstract, figures, conclusions. At the end you must be able to complete this sentence: *"Before, people did it like this; they change this; and they say they gain this much on this data."* If you cannot, the paper is badly written or it is not your field.

**Second pass.** The method and the main table. Formulas are read in words: what goes in, what comes out, what is new compared with what you know.

**Third pass.** Only if you want to redo it. Here the appendix matters: learning rate, number of epochs, how the data was prepared.

### From a claim to a proof

The abstract contains **claims**. For each one look for the proof and write it in one line.

| The claim | Where the proof is | What it is compared with | What it does not say |
|---|---|---|---|
| It improves generalisation | Tables on images, speech, tabular data | The same model without mixup | Whether it holds with 500 examples |
| It learns wrong labels by heart less | Table with corrupted labels | A normal model and dropout | Whether it holds with small networks |

It is the table you need to decide. The fourth column is the most important, because it usually **describes you**.

### The method in two lines

Mixup takes two random examples and blends them, in the same proportion, both in the image and in the answer:

$$\tilde{x} = \lambda \, x_i + (1 - \lambda) \, x_j \qquad \tilde{y} = \lambda \, y_i + (1 - \lambda) \, y_j$$

![Two digits blended](figures/blend.en.svg)

The letter $\lambda$ is a random number between 0 and 1, drawn from a distribution called Beta. The idea: if between a 3 and a 7 the network has to change its answer **gradually**, it cannot learn every single example by heart.

### Reading a table of results

Start from the **caption**: it says which metric, on which data, with how many runs. Then look at the strongest baseline, not the first row. Compute the difference both in points and in mistakes: going from 97% to 98% is a single point, but it removes one mistake in three. Finally look for what is missing: the cost, the variation between runs, a dataset that others use and is not here. Absences often tell more than numbers.

### When an improvement is real

Three questions, in this order.

1. **Is it larger than chance?** The same model, with another seed, gives another number. You need the difference over several runs, with its range.
2. **Is the comparison fair?** The new method usually receives far more care than the baseline.
3. **Does it come from the idea?** Perhaps a part of the method is enough, or something simpler that has the same effect. You find out with an **ablation**: you remove one piece at a time.

## Build it

### Step 1: translating the formula

We use the handwritten digits of scikit-learn: 500 for training, 500 for the choices, the rest for the test. A two-line formula becomes a two-line function. Then you check by eye.

```python
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32); y = torch.tensor(y)
order = torch.tensor(np.random.default_rng(0).permutation(len(X)))
tr, va, te = order[:500], order[500:1000], order[1000:]          # few examples: easy to overfit

def mix(x, t, a, rng):
    """Equation 1 of the paper: a random blend of two examples and of their two answers"""
    lam = rng.beta(a, a); other = torch.tensor(rng.permutation(len(x)))
    return lam * x + (1 - lam) * x[other], lam * t + (1 - lam) * t[other]

rng = np.random.default_rng(1); some = tr[3:7]; t = F.one_hot(y[some], 10).float()
mx, mt = mix(X[some], t, 1.0, rng)
print("answers before:", y[some].tolist())
for row in mt: print("blended:", {k: round(v, 2) for k, v in enumerate(row.tolist()) if v > 0})
```
```text
answers before: [2, 5, 6, 6]
blended: {2: 0.42, 5: 0.58}
blended: {5: 0.42, 6: 0.58}
blended: {6: 1.0}
blended: {2: 0.58, 6: 0.42}
```

An image that is half 2 and half 5 has an answer that is half 2 and half 5. Two blended 6s stay a 6. The translation is right. This ten-second check finds most of the mistakes.

### Step 2: the baseline first

The rule everybody would like to skip: **no new method until the baseline matches**. Ten identical runs, only the seed changes.

```python
def train(blend=None, seed=0, noise=0.0, epochs=60, lr=3e-3, width=256, split=te):
    """One run. `blend` receives a batch and gives back another one. Returns the accuracy"""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    t = y[tr].clone(); bad = torch.tensor(rng.random(len(tr)) < noise)
    t[bad] = torch.tensor(rng.integers(0, 10, int(bad.sum())))   # some labels become random
    T = F.one_hot(t, 10).float()
    net = nn.Sequential(nn.Linear(64, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                        nn.Linear(width, 10))
    opt = torch.optim.Adam(net.parameters(), lr)
    for _ in range(epochs):
        for i in torch.tensor(rng.permutation(len(tr))).split(50):
            bx, bt = X[tr][i], T[i]
            if blend: bx, bt = blend(bx, bt, rng)
            loss = F.cross_entropy(net(bx), bt); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return (net(X[split]).argmax(1) == y[split]).float().mean().item()

base = [train(seed=s) for s in range(10)]
print(f"baseline, ten seeds: mean {np.mean(base):.1%}, from {min(base):.1%} to {max(base):.1%}")
```
```text
baseline, ten seeds: mean 96.8%, from 96.4% to 97.1%
```

Between the worst and the best run there are 0.7 points. Anyone claiming a gain of 0.4 with a single run is saying nothing.

### Step 3: the first claim

"It improves generalisation." For each seed we compare the two methods, then we compute a range on the difference.

```python
def compare(a, b):
    """Same seeds in both: look at the difference run by run, with a 95% range"""
    d = np.array(b) - np.array(a); r = np.random.default_rng(0)
    means = d[r.integers(0, len(d), (5000, len(d)))].mean(1)
    lo, hi = np.percentile(means, (2.5, 97.5))
    return f"{d.mean():+.1%} (from {lo:+.1%} to {hi:+.1%}), better in {(d > 0).sum()} of {len(d)}"

mixup = lambda x, t, rng: mix(x, t, 1.0, rng)
ours = [train(mixup, s) for s in range(10)]
print(f"clean labels: {np.mean(base):.1%} -> {np.mean(ours):.1%}, {compare(base, ours)}")
```
```text
clean labels: 96.8% -> 96.6%, -0.2% (from -0.4% to +0.1%), better in 5 of 10
```

![Ten runs per method](figures/seeds.en.svg)

*One dot per run. The white line is the average.*

Here mixup does **not** help: the range contains zero. Is the paper wrong? No. It was tried on much larger networks and harder problems. Our baseline is already at 97%, and there is little left to gain. The correct result to report is: *"in our conditions, no measurable difference"*.

### Step 4: the second claim

"It learns wrong labels by heart less." Now 20% or 40% of the training labels are replaced with a random digit. The test stays clean.

```python
noisy = {}
for share in (0.2, 0.4):
    a, b = ([train(f, s, share) for s in range(10)] for f in (None, mixup))
    noisy[share] = (a, b)
    print(f"{share:.0%} wrong labels: {np.mean(a):.1%} -> {np.mean(b):.1%}, {compare(a, b)}")
```
```text
20% wrong labels: 83.0% -> 87.8%, +4.8% (from +3.7% to +5.9%), better in 10 of 10
40% wrong labels: 67.7% -> 76.2%, +8.5% (from +7.1% to +10.3%), better in 10 of 10
```

This time it is clear-cut: +8.5 points, ten seeds out of ten. The claim is **reproduced**. Here most people stop, and open the pull request.

### Step 5: taking it apart

Where do those 8.5 points come from? We try only the blended images, only the blended answers, and a stranger: a little random noise on the pixels, which has nothing to do with mixup.

```python
def inputs_only(x, t, rng):                                      # blends images, keeps one answer
    lam = max(l := rng.beta(1, 1), 1 - l); other = torch.tensor(rng.permutation(len(x)))
    return lam * x + (1 - lam) * x[other], t

def answers_only(x, t, rng): return x, mixup(x, t, rng)[1]       # softer answers, same images

def plain_noise(x, t, rng): return x + 0.2 * torch.randn_like(x), t

pieces = {"images only": inputs_only, "answers only": answers_only, "random noise": plain_noise}
ablation = {"nothing": noisy[0.4][0], "whole method": noisy[0.4][1]}
ablation |= {name: [train(f, s, 0.4) for s in range(10)] for name, f in pieces.items()}
for name, got in ablation.items(): print(f"{name:13}{np.mean(got):.1%}  spread {np.std(got):.1%}")
```
```text
nothing      67.7%  spread 2.9%
whole method 76.2%  spread 2.0%
images only  73.8%  spread 2.4%
answers only 78.8%  spread 5.5%
random noise 78.7%  spread 2.3%
```

![The ablation](figures/pieces.en.svg)

*The dot is the average, the line shows how much the runs vary.*

Random noise reaches 78.7%: **at least as much** as the whole method. So, on this problem, the credit does not go to the elegant idea. Anything that makes learning by heart harder helps.

The paper had done a similar ablation, noise included, and had found the opposite: mixup clearly better, noise almost useless. With a deep network, on photographs. There is no contradiction. There is proof that an ablation **must be redone in your conditions**.

### Step 6: a fair comparison

One suspicion remains. With wrong labels, 60 epochs of training are a lot: the baseline has all the time to learn them. What if it stopped earlier? For each method we look for the best number of epochs on the 500 validation examples, then go back to the test.

```python
lengths = (3, 5, 10, 20, 60)
table = {name: {e: np.mean([train(f, s, 0.4, e, split=va) for s in range(5)]) for e in lengths}
         for name, f in (("baseline", None), ("mixup", mixup))}
for name, row in table.items(): print(f"{name:9}", {e: f"{v:.1%}" for e, v in row.items()})
fair = [[train(f, s, 0.4, max(table[n], key=table[n].get)) for s in range(10)]
        for n, f in (("baseline", None), ("mixup", mixup))]
print(f"each with its best length: {np.mean(fair[0]):.1%} -> {np.mean(fair[1]):.1%}")
print(compare(*fair))
```
```text
baseline  {3: '82.4%', 5: '88.4%', 10: '87.0%', 20: '80.9%', 60: '67.4%'}
mixup     {3: '81.4%', 5: '87.5%', 10: '90.2%', 20: '87.7%', 60: '76.9%'}
each with its best length: 88.3% -> 89.6%
+1.3% (from -0.1% to +2.7%), better in 6 of 10
```

![Epochs and result](figures/fairness.en.svg)

*Same methods, same data. The headline of the paper depends on where you cut the chart.*

The baseline stopped at 5 epochs reaches 88.3%: **twenty points** more than before, with no new method at all. The advantage of mixup drops to 1.3 points, with a range that touches zero.

Something useful is still left: mixup loses less if you forget to stop. It is a real merit, but a different one from the headline.

(A detail to declare: the validation set here has clean labels. If yours are dirty too, choosing the epochs becomes harder.)

### Step 7: the gain from nothing

The last trap is not about the method but about who tries it. Let us take two **identical** methods. Of the first we make many attempts and keep the best. Of the second we make one.

```python
r = np.random.default_rng(0); real, spread, trials = 0.80, 0.015, 4000       # two identical methods
for tries in (1, 5, 20, 50):
    gain = (r.normal(real, spread, (trials, tries)).max(1) - r.normal(real, spread, trials)).mean()
    print(f"best of {tries:2} attempts against a single baseline: {gain:+.1%} from nothing")
```
```text
best of  1 attempts against a single baseline: -0.0% from nothing
best of  5 attempts against a single baseline: +1.7% from nothing
best of 20 attempts against a single baseline: +2.8% from nothing
best of 50 attempts against a single baseline: +3.3% from nothing
```

![The advantage of attempts](figures/lucky.en.svg)

*With 20 attempts you "gain" almost 3 points without having invented anything.*

No bad faith is needed: whoever proposes a method works on it for months, and launches the baseline with the default values. The rule is simple: **the same number of attempts for everyone**, and the choice made on the validation set.

Run it: `python learn.py run 54`.

## In production

### A paper's card

One page, always the same, in a shared folder. After a year it is worth more than any survey.

```markdown
# mixup (2017) — read on 12 March, 2 days
**In one sentence:** it blends pairs of examples and their answers.
**It concerns us because:** the labels of complaints are wrong in about 15% of cases.

| Claim | For us | Conditions |
|---|---|---|
| Better with clean data | no, -0.2 (from -0.4 to +0.1) | 10 seeds, 500 examples |
| Withstands wrong labels | yes, +8.5, but only +1.3 when stopping in time | 40% wrong |

**What we do:** early stopping at once (free). Mixup to be tried again on the large model.
**Code:** branch paper/mixup, `python repro.py --seeds 10`
**Reopen if:** we move to a deeper network.
```

The last line avoids having the discussion again in six months, or not having it when conditions have changed.

### Redoing it without losing a month

1. **Set a time limit.** Two days, then you decide whether to go on.
2. **Start from the official code**, if it exists. First run it as it is, then change one thing at a time.
3. **Baseline.** It must be within the variation between seeds of the paper's number.
4. **Method**, on the same dataset.
5. **Your data**, with your best baseline.

### When the numbers do not match

| Symptom | First hypothesis |
|---|---|
| Lower baseline | Data preparation, augmentation, fewer epochs |
| Higher baseline | Contaminated test, or a metric computed differently |
| Method identical to the baseline | The new code is not really being executed |
| It works only with their code | A trick not written in the text: compare the configurations |
| One seed in five blows up | Learning rate at the limit, missing warm-up |

When in doubt, write to the authors. A precise question, with your code and your numbers, often gets an answer.

### Choosing what to read

Do not chase everything. These work well: two or three people you trust, the proceedings of one conference a year, a reading round in the team where one person a week presents **a card**, not slides. Give precedence to papers with code, with several seeds, with an ablation and with a seriously written section on limitations.

An LLM can summarise, find the right table, explain a symbol. It cannot tell you whether the result holds for you. And always check against the text the numbers it reports.

### When the paper is yours

Whether you write for a conference or for an internal document, the same list applies: claims and proofs side by side, several seeds with a range, a well-kept baseline, an ablation, the command to redo each table, and what did **not** work.

## Where it breaks

- **Choosing on the test.** If the best epochs are decided by looking at the test, the gain is fake. You need a separate validation set.
- **Comparing with numbers from other papers.** Different resolution, data and tricks. Run the baseline again in your code.
- **An average without its spread.** 78.8 and 76.2 look different. With a variation between runs of 5 points they are not.
- **Bold in the table.** It says who has the highest number, not whether the difference matters.
- **Ignoring the cost.** Half a point more for three times the computing. Always look for the missing column.
- **A wrong ablation.** Removing a piece without tuning the rest again can penalise it unfairly.
- **"It does not work."** You have shown that it does not work *in your case, with your implementation*. Write it like that.

## Key terms

| Term | What it means |
|---|---|
| Abstract | The opening summary, where the claims are |
| Baseline | The simple or previous method you compare with |
| Seed | The number from which all the random choices of a run start |
| Ablation | Removing one piece at a time to see how much it matters |
| Reproducible | Same code, same data, same result |
| Replicable | Different code and data, same conclusion |
| State of the art (*SOTA*) | The best published result on a dataset |
| Early stopping | Stopping the training when validation stops improving |
| Paired comparison | A difference computed run by run, with equal seeds |

## Exercise: A fair comparison between two methods

Write the tools for judging an improvement, yours or a paper's.

- **`mixup`** applies the paper's formula to a batch. *Hint: use the same `lam` and the same order for images and answers.*
- **`paired`** computes the average difference and a bootstrap range between runs with the same seeds. *Hint: redraw the differences, not the two groups separately.*
- **`verdict`** translates the range into a sentence: "better", "worse" or "no evidence".
- **`fair_choice`** chooses the configuration on the validation set and returns the result on the test.
- **`lucky_gain`** estimates how much you gain, between identical methods, by keeping the best of n attempts.
- **`ablation`** computes how much is lost by removing each piece from the complete method.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 54
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **The hidden parameter.** Mixup depends on `a`, which here is 1. Try 0.1, 0.4, 2 and 8 with 40% wrong labels. *Hint: choose on the validation set, then measure once on the test.*
2. **A larger network.** Redo steps 5 and 6 with `width=1024`. Does the ablation change? *Hint: 5 seeds are enough to get an idea, 10 to conclude.*
3. **Dirty validation.** Dirty the validation labels too and repeat step 6. Can you still choose the right epochs? *Hint: the order between the options matters more than the value.*
4. **A paper of yours.** Choose one with code, that can be tried in less than an hour, and write its card. *Hint: start from a single claim, the most useful one for you.*

**Done when** you have a one-page card with the claims next to your numbers, at least five seeds per method, a baseline looked after as much as the new method, an ablation, one command that redoes everything, and a written decision.

## Check your understanding

**1. A paper claims +8.5 points over the baseline. What is the first thing to check?**

- **A.** Whether the baseline was looked after as much as the new method
- **B.** The number of citations
- **C.** Whether the code is in PyTorch

<details>
<summary>Answer</summary>

**A.** In our experiment, choosing the best number of epochs for the baseline too, 8.5 points become 1.3.

</details>

**2. You redid the experiment once and the method wins by 0.4 points. What do you conclude?**

- **A.** It works
- **B.** It does not work
- **C.** Nothing: two different seeds of the same method are just as far apart

<details>
<summary>Answer</summary>

**C.** You need several runs with the same seeds for both methods, and a range on the difference.

</details>

**3. What is an ablation for?**

- **A.** To make the model lighter
- **B.** To understand which part of the method produces the improvement
- **C.** To clean the data

<details>
<summary>Answer</summary>

**B.** You remove one piece at a time. Sometimes you find that a much simpler part is enough.

</details>

**4. Your result is far from the paper's. Where do you start?**

- **A.** From the new method
- **B.** From the baseline: if that does not match, the mistake is in your setup
- **C.** You write that the paper is wrong

<details>
<summary>Answer</summary>

**B.** The baseline is the best documented part. Until it matches, any comparison is useless.

</details>

**5. You take the best of 20 attempts and compare it with a baseline launched once. What do you get?**

- **A.** A gain that exists even between two identical methods
- **B.** A cautious estimate
- **C.** The same result as the average

<details>
<summary>Answer</summary>

**A.** The maximum of many random numbers is always high. With our values, about 2.8 points from nothing.

</details>

## Go deeper

- [mixup: beyond empirical risk minimization](https://arxiv.org/abs/1710.09412)
- [How to read a paper (S. Keshav)](https://www.cs.princeton.edu/courses/archive/fall10/cos597B/papers/howtoread-keshav.pdf)
- [Improving reproducibility in machine learning research](https://arxiv.org/abs/2003.12206)

---

[← 53. MLOps: keeping a model alive for years](../../08-mlops-making-the-system-last/53-mlops/README.md) &nbsp;·&nbsp; [55. Profiling: where time and memory go, on CPU and GPU →](../55-profiling-performance/README.md)
