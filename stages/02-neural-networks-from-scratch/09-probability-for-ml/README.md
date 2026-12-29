[Computer Vision Engineer from scratch](../../../README.md) / [Neural networks from scratch](../README.md)

# Probability: reasoning under uncertainty

Distributions, expected value, conditional probability and Bayes' theorem, all the way to writing a spam filter and seeing how an LLM picks the next word.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/09-probability-for-ml/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/probability-for-ml)

## Why you need it

You take a test for a disease that affects 1% of people. The test is good: it catches 90 ill people out of 100, and among healthy people it is wrong only 9 times out of 100. The result is positive. **How likely are you to be ill?**

Almost everyone answers "around 90%". The right answer is **less than 10%**. It is not a trick: it is what really happens, and soon you will see it by counting people one by one.

Our instinct for probability works badly. Artificial intelligence models, though, speak nothing else:

- an image classifier does not say "cat", it says "cat, 73%";
- a spam filter decides from the probability that a message is unwanted;
- a language model, at every step, computes how likely each possible next word is, and draws one.

If you cannot read these percentages, you risk trusting a model too much, or throwing away the right one. What is more, almost every formula used to train a model comes from a question about probability: "which parameters make the data I have seen most plausible?".

In this lesson you start by rolling a die and end up writing a small spam filter that learns from six messages. Along the way you will meet distributions, expected value, conditional probability and Bayes' theorem.

You need the lesson on vectors and the one on logarithms: remember that the logarithm turns products into sums? Here you will use it for real.

## How it works

### What a probability is

A probability is a number between 0 and 1 that says how much we expect an event to happen. 0 means "impossible", 1 "certain", 0.5 "one time in two". We often write it as a percentage: 0.25 and 25% are the same thing.

A concrete way to understand it is **frequency**. Saying that the probability of a six is $\frac{1}{6}$ means that if you roll the die a huge number of times, a six will come up about one time in six. "A huge number" is the important part: in ten rolls anything can happen.

![The share of sixes as the number of rolls grows](figures/frequency.en.svg)

*A die simulated on a computer. At first the share swings a lot, then it approaches 1/6. The horizontal axis is logarithmic.*

This behaviour is called the **law of large numbers**. Be careful about what it does *not* say. If you get five heads in a row, the coin does not have to catch up with some tails: on the sixth flip the probability is still 50%. The initial streak is not compensated for, only diluted by thousands of later flips.

Two rules always hold:

- if you list every possible outcome, their probabilities **add up to 1**, because something has to happen;
- the probability that an event does **not** happen is 1 minus the probability that it does. If it rains with probability 0.3, it does not rain with probability 0.7.

### Distributions

A **random variable** is a number that depends on chance, like the result of a die. Its **distribution** is the list of possible values with their probabilities. For a die it is very simple: six values, all with $\frac{1}{6}$. If instead you roll two dice and add them up, some totals are easier than others. You can get 7 in six ways (1+6, 2+5, 3+4 and the reverse), 2 in only one:

![Distribution of one die and of the sum of two dice](figures/dice.en.svg)

*The height of each bar is the probability of that outcome. In each chart the bars add up to 1.*

The output of the softmax, which you wrote in the lesson on exponentials and logarithms, is a distribution: many classes, each with its own probability, adding up to 1.

### Expected value and variance

If you roll a die many times, what is the average? Multiply each value by its probability and add up. The result is called the **expected value** and is written $E[X]$:

$$
E[X] = \sum_x x \cdot P(x) = 1 \cdot \tfrac{1}{6} + 2 \cdot \tfrac{1}{6} + \dots + 6 \cdot \tfrac{1}{6} = 3.5
$$

Did you recognise the dot product? That is exactly what it is, between the vector of values and the vector of probabilities. Note that 3.5 is not a possible result for a die: it is the average over many rolls, not a prediction for a single one.

Expected value helps you make decisions. A scratch card costs 5 euros and pays 100 euros with probability 0.02. On average you collect $100 \cdot 0.02 = 2$ euros: with each card you lose 3 euros.

The mean does not tell the whole story, though. Two couriers who deliver in 25 minutes on average are very different, if one is always on time and the other swings between 10 and 45. To measure how far values stray from the mean, usually written $\mu$ ("mu"), we use the **variance**:

$$
\text{Var}(X) = E\left[(X - \mu)^2\right] \qquad\qquad \sigma = \sqrt{\text{Var}(X)}
$$

Take the distance of each value from the mean, square it, and average those squares. The square root, $\sigma$ ("sigma"), is the **standard deviation**, and it is handier because it has the same unit as the data: minutes, euros, centimetres. (Yes, it is the same letter used for the sigmoid. You can tell from the context.)

### The normal distribution

Many quantities behave the same way: many values near the mean, few far away, and a symmetric fall on both sides. People's height is one example. This bell shape is called the **normal distribution**, or Gaussian, and it is described by just two numbers, the mean $\mu$ and the standard deviation $\sigma$:

$$
p(x) = \frac{1}{\sigma\sqrt{2\pi}}\; e^{-\frac{(x - \mu)^2}{2\sigma^2}}
$$

No need to remember it. Just look at how it is built: the exponent holds the squared distance from the mean, with a minus sign. The further away you go, the more negative the exponent and the closer $e$ to that power gets to zero. The piece in front only makes the total equal 1.

![A bell curve with percentages](figures/normal.en.svg)

*Heights with mean 170 cm and standard deviation 8 cm: 68% of people are between 162 and 178, 95% between 154 and 186.*

The rule of thumb is **68-95-99.7**: about 68% of values lie within one standard deviation of the mean, 95% within two, 99.7% within three. When someone says a value is "five sigma", they mean it is almost impossible that it happened by chance.

There is a difference from the die. Height can take infinitely many values, so the probability of being *exactly* 170.000 cm tall is zero. For continuous quantities you always ask for the probability of an **interval**, that is the area under the curve. The height of the curve is called the **density**, and it can even exceed 1.

You will use it to choose the initial weights of a network: they are drawn from a normal with mean zero and a small standard deviation.

### Conditional probability: what changes if I know something more

The probability that it rains today is, say, 20%. But if you look outside and see black clouds, it goes up to 70%. The world has not changed: what you know has. **Conditional probability** is written with a vertical bar, read "given that":

$$
P(\text{rain} \mid \text{clouds}) = \frac{P(\text{rain and clouds})}{P(\text{clouds})}
$$

You narrow your attention to cloudy days only, and among those you count the rainy ones.

A language model computes exactly this: the probability of the next word **given** the previous ones.

![The probabilities of the words that complete a sentence](figures/next-word.en.svg)

*P(word | "the cat sleeps on the"): change the sentence and the whole distribution changes.*

If knowing one thing does not change the probability of the other, the two events are **independent**. That is the case for two coin flips. Only for independent events can you multiply probabilities directly: two heads in a row have probability $0.5 \cdot 0.5 = 0.25$.

Mind the order: $P(A \mid B)$ and $P(B \mid A)$ are different things. The probability of having four legs given that you are a cat is almost 1. The probability of being a cat given that you have four legs is much lower, because there are also dogs, horses and tables.

### Bayes' theorem, by counting people

Back to the medical test. You know the probability that the test is positive if you are ill: 90%. But you care about the reverse: the probability of being ill if the test is positive. Before using formulas, imagine **1,000 people**:

- 1% are ill: **10 people**. The test catches 90% of them, that is **9**;
- the other **990** are healthy. The test is wrong on 9% of them, that is on about **89**.

There are $9 + 89 = 98$ positives in all, and only 9 are ill. The answer is $\frac{9}{98} \approx 9\%$.

![A thousand people, coloured by illness and test result](figures/bayes.en.svg)

*If you test positive you are one of the coloured dots. Almost all of them are orange: healthy.*

The point is that healthy people are so many. Even a small percentage of errors on a huge group produces more positives than all the ill people put together.

**Bayes' theorem** is the same reasoning written in symbols:

$$
P(\text{ill} \mid \text{positive}) = \frac{P(\text{positive} \mid \text{ill}) \cdot P(\text{ill})}{P(\text{positive})} = \frac{0.90 \cdot 0.01}{0.90 \cdot 0.01 + 0.09 \cdot 0.99} \approx 0.092
$$

Each piece has a name:

- $P(\text{ill}) = 0.01$ is the **prior**: what you thought before seeing the result;
- $P(\text{positive} \mid \text{ill}) = 0.90$ is the **likelihood**: how compatible the result is with the disease;
- $P(\text{ill} \mid \text{positive}) = 0.092$ is the **posterior**: what you think afterwards.

Today's posterior becomes tomorrow's prior. If you repeat the test with an independent method and it is positive again, you start from 9.2% and reach 50%. Bayes is the rule for **updating an opinion when new information arrives**, and it explains why extraordinary claims need extraordinary evidence: if the prior is tiny, a single piece of evidence is not enough.

### Maximum likelihood: choosing the most plausible explanation

You find a coin and flip it ten times: 7 heads and 3 tails. What is its probability $p$ of heads? You cannot know for sure, but you can ask, for each possible value, how likely those exact flips would be:

$$
L(p) = p^7 \cdot (1 - p)^3
$$

This function is the likelihood of $p$. With $p = 0.5$ it is about 0.00098, with $p = 0.9$ it is 0.00048, with $p = 0.7$ it is 0.0022, the highest value of all.

![The likelihood of p after seven heads and three tails](figures/likelihood.en.svg)

*The most plausible value is 0.7, but 0.6 and 0.8 are almost as plausible: ten flips are few.*

Choosing the value that makes the likelihood highest is called **maximum likelihood**. It is the question from the beginning: which parameters make the data I have seen most plausible? A neural network does the same, with billions of parameters instead of one. Two lessons from now you will see that minimising cross-entropy, the most common loss, is exactly this.

In practice you maximise the **logarithm** of the likelihood, for the reasons you know: products become sums and there is no underflow. The location of the maximum stays the same.

$$
\log L(p) = 7 \log(p) + 3 \log(1 - p)
$$

### Naive Bayes: a spam filter made of counts and logarithms

Let's put it all together. You want to know whether a message is spam from the words it contains. Bayes says:

$$
P(\text{spam} \mid \text{words}) \propto P(\text{spam}) \cdot P(\text{words} \mid \text{spam})
$$

The symbol $\propto$ is read "is proportional to": we leave out the denominator, which is the same for "spam" and "normal", and divide by the total at the end.

The hard piece is $P(\text{words} \mid \text{spam})$: you will never see the same message twice, so you cannot count how frequent it is. So we make a simplifying assumption: words are independent of each other. Then you only need to multiply the probability of each word:

$$
P(\text{words} \mid \text{spam}) \approx \prod_i P(\text{word}_i \mid \text{spam})
$$

The symbol $\prod$, a Greek P, is like $\sum$ but with multiplications. The assumption is false ("New" and "York" are hardly independent), and that is why the method is called *naive*. Yet it works surprisingly well, because to decide you do not need the exact probability: it is enough for the right category to have the highest value.

The probability of a word is estimated by counting. There is a trap: if the word "lunch" never appears in spam, its probability is zero, and one zero wipes out the whole product. The remedy is to pretend you have seen every word of the vocabulary once more. It is called **Laplace smoothing**:

$$
P(\text{word} \mid \text{spam}) = \frac{\text{times it appears in spam} + 1}{\text{total words in spam} + \text{words in the vocabulary}}
$$

Finally, as usual, you add logarithms instead of multiplying probabilities.

## Build it

### Step 1: rolling a die a hundred thousand times

`rng.integers(1, 7)` draws whole numbers from 1 to 6 (the right end is excluded). `rolls[:n] == 6` produces a list of true and false, and its mean is the share of "true", because true counts as 1 and false as 0. You will use this trick all the time.

```python
import numpy as np
rng = np.random.default_rng(0)

rolls = rng.integers(1, 7, size=100_000)          # a die: whole numbers from 1 to 6
for n in (10, 100, 1000, 100_000):
    print(f"after {n:>7,} rolls: share of sixes {(rolls[:n] == 6).mean():.3f}")

values, p = np.arange(1, 7), np.full(6, 1 / 6)
mean = (values * p).sum()
variance = ((values - mean) ** 2 * p).sum()
print(f"formula:  mean {mean:.2f}, standard deviation {variance ** 0.5:.2f}")
print(f"measured: mean {rolls.mean():.2f}, standard deviation {rolls.std():.2f}")
```
```text
after      10 rolls: share of sixes 0.100
after     100 rolls: share of sixes 0.160
after   1,000 rolls: share of sixes 0.174
after 100,000 rolls: share of sixes 0.165
formula:  mean 3.50, standard deviation 1.71
measured: mean 3.50, standard deviation 1.71
```

After 10 rolls the share of sixes is 10%, after 100,000 it is 16.5%, very close to $\frac{1}{6} \approx 16.7\%$. The measured mean and standard deviation match those given by the formula.

### Step 2: the medical test, by formula and by simulation

The function `bayes` applies the formula. Then we check it with a million simulated people: each one gets the disease and the test result at random. `np.where(ill, a, b)` takes the value from `a` for ill people and from `b` for healthy ones.

```python
def bayes(prior, sensitivity, false_alarm):
    positive = sensitivity * prior + false_alarm * (1 - prior)   # every way to test positive
    return sensitivity * prior / positive

print(f"formula: {bayes(0.01, 0.90, 0.09):.3f}")

people = 1_000_000
ill = rng.random(people) < 0.01
positive = np.where(ill, rng.random(people) < 0.90, rng.random(people) < 0.09)
print(f"simulation: {ill[positive].mean():.3f}")

second = bayes(bayes(0.01, 0.90, 0.09), 0.90, 0.09)                # a second positive test
print(f"after a second positive test: {second:.3f}")
```
```text
formula: 0.092
simulation: 0.092
after a second positive test: 0.503
```

Formula and simulation give the same 9.2%. A second positive test brings the probability to about 50%. This holds only if the errors of the two tests are independent: repeating the same test, with the same flaw, adds almost nothing.

When a probability formula does not convince you, simulate. It takes a few lines, and the computer has no prejudices.

### Step 3: the 68-95-99.7 rule

`rng.normal` draws numbers from a normal distribution. `np.abs` is the absolute value, that is the distance from the mean without its sign.

```python
heights = rng.normal(loc=170, scale=8, size=100_000)   # mean 170 cm, standard deviation 8
for k in (1, 2, 3):
    inside = np.abs(heights - 170) < k * 8
    print(f"within {k} standard deviations: {inside.mean():.1%}")
```
```text
within 1 standard deviations: 68.2%
within 2 standard deviations: 95.4%
within 3 standard deviations: 99.7%
```

### Step 4: finding the most plausible coin

We try 99 values of $p$, from 0.01 to 0.99, and compute the log-likelihood of each. `flips.sum()` counts heads, `(1 - flips).sum()` counts tails.

```python
flips = np.array([1, 1, 0, 1, 1, 0, 1, 1, 0, 1])                   # 7 heads, 3 tails
guesses = np.linspace(0.01, 0.99, 99)

log_likelihood = flips.sum() * np.log(guesses) + (1 - flips).sum() * np.log(1 - guesses)
print("most plausible p:", guesses[log_likelihood.argmax()].round(2))
for p in (0.5, 0.7, 0.9):
    print(f"p = {p}: these ten flips have probability {p ** 7 * (1 - p) ** 3:.6f}")
```
```text
most plausible p: 0.7
p = 0.5: these ten flips have probability 0.000977
p = 0.7: these ten flips have probability 0.002224
p = 0.9: these ten flips have probability 0.000478
```

0.7 wins, the observed share of heads. The probabilities in the second part are tiny even for the best value, and that is normal: any exact sequence of ten flips is rare. Only the comparison matters.

### Step 5: the spam filter

Six messages, three spam and three normal. `Counter` counts how many times each word appears. `word_probabilities` applies the formula with smoothing. To classify a text, you add up the logarithms for the two categories. At the end you have to go from two sums of logarithms to one probability: the sigmoid of their difference does it, and that is what the last line of the function computes.

```python
from collections import Counter

spam = ["win a free prize", "free prize now", "win money now"]
normal = ["meeting now", "lunch at noon", "free for lunch"]
vocabulary = {w for text in spam + normal for w in text.split()}

def word_probabilities(texts):
    counts = Counter(w for text in texts for w in text.split())
    total = sum(counts.values()) + len(vocabulary)   # +1 for each word of the vocabulary
    return {w: (counts[w] + 1) / total for w in vocabulary}

p_spam, p_normal = word_probabilities(spam), word_probabilities(normal)
print("P(free | spam)   =", round(p_spam["free"], 3))
print("P(free | normal) =", round(p_normal["free"], 3))

def spam_probability(text):
    known = [w for w in text.split() if w in vocabulary]
    s = np.log(0.5) + sum(np.log(p_spam[w]) for w in known)        # log(prior) + sum of logs
    n = np.log(0.5) + sum(np.log(p_normal[w]) for w in known)
    return 1 / (1 + np.exp(n - s))

for text in ("free money", "lunch meeting", "free lunch"):
    print(f"{text:14s} spam with probability {spam_probability(text):.2f}")
```
```text
P(free | spam)   = 0.143
P(free | normal) = 0.105
free money     spam with probability 0.71
lunch meeting  spam with probability 0.12
free lunch     spam with probability 0.29
```

"free money" is probably spam (71%), "lunch meeting" is not (12%). The third case is the most interesting: "free" appears more often in spam, but "lunch" weighs more on the other side, and the total is 29%. The filter combines several clues, which is exactly what a list of forbidden words cannot do.

### Step 6: choosing the next word

A model has computed the probabilities of four words. It has two options: always take the most likely, or **draw** one at random following the probabilities.

```python
words = ["floor", "sofa", "roof", "moon"]                          # "the cat sleeps on the ..."
p = np.array([0.35, 0.45, 0.15, 0.05])

drawn = rng.choice(words, size=10_000, p=p)
print("always the most likely:", words[p.argmax()])
print("first ten draws:", " ".join(drawn[:10]))
print({w: round(float((drawn == w).mean()), 3) for w in words})
```
```text
always the most likely: sofa
first ten draws: floor floor floor floor sofa sofa sofa floor sofa floor
{'floor': 0.351, 'sofa': 0.454, 'roof': 0.146, 'moon': 0.049}
```

Drawing 10,000 times, each word comes up with the frequency it deserves. That is why, if you ask a chatbot the same question twice, you often get two different answers: there is a draw at every word.

Run it: `python learn.py run 9`.

## In production

### The base rate decides everything

You are building a model that flags fraudulent transactions, one in every 1,000. The model catches 95% of them and is wrong on only 1% of the regular ones. With 100,000 transactions a day you get 95 real frauds and 999 false alarms: out of every eleven or twelve flags, only one is right. Before putting a model online always do this sum, with the **real** frequency of the event. On a balanced test dataset, half and half, the same model looks almost perfect.

### A network's probabilities are not always reliable

If a model says "90%" on a thousand cases, is it right about 900 times? It should be, and in that case it is called **calibrated**. Many neural networks, however, are overconfident, and an LLM that answers "I am 95% sure" is writing a plausible sentence, not reporting a calculation. If you use a probability to make decisions, such as whether a person should check an answer, verify calibration on your own data first.

### The random seed

`np.random.default_rng(0)` sets the starting point of the random number generator, the **seed**: with the same seed you get the same numbers every time, and an experiment becomes repeatable. But beware: if a result is good with seed 0 and terrible with seed 1, it is not a good result. Always try more than one.

### Naive Bayes is still useful

It is old, but it trains in a few milliseconds, works with little data and can be explained to anyone. Before paying an LLM to classify messages, measure how well it does. In scikit-learn it is `sklearn.naive_bayes.MultinomialNB`.

## Where it breaks

**You swap P(A | B) with P(B | A).** "90% of ill people test positive" does not mean "90% of people who test positive are ill". It is the mistake of the medical test, and professionals make it too. When in doubt, imagine 1,000 people and count.

**You expect chance to even out.** After five reds at roulette, black is not more likely. Every spin starts from scratch.

**You multiply the probabilities of linked events.** If two servers are in the same room, the probability that they fail together is not the product of the two: if the power goes, both stop. The product holds only for independent events.

**You leave a probability at zero.** "It never happened in my data" does not mean "it is impossible". A single new word zeroes a whole message. Use smoothing.

**You take the expected value for the most common value.** On average a die gives 3.5, which never comes up. And if nine customers out of ten spend 10 euros and one spends 1,000, the average is 109 euros: it describes nobody.

**You use too little data to estimate a frequency.** Three successes in three attempts do not mean a 100% probability. How far you can trust an estimate is the topic of the next lesson.

## Key terms

| Term | What it means |
|---|---|
| Probability | A number between 0 and 1 that says how much an event is expected to happen |
| Distribution | The list of possible outcomes with their probabilities, which add up to 1 |
| Expected value | The average over a huge number of trials |
| Variance | The average of the squared distances from the mean |
| Standard deviation | The square root of the variance: how far values usually are from the mean |
| Normal distribution | The bell curve, described by mean and standard deviation |
| Conditional probability | The probability of an event given that another one happened |
| Independent events | Events where knowing about one does not change the probability of the other |
| Prior | What you think before seeing the data |
| Likelihood | How probable the observed data are, if a hypothesis is true |
| Posterior | What you think after seeing the data |
| Maximum likelihood | Choosing the parameters that make the observed data most probable |
| Naive Bayes | A classifier that treats words as independent of each other |
| Smoothing | Adding a small count to everything, so no probability is zero |
| Seed | The number that makes a random sequence repeatable |

## Exercise: A complete spam filter

The filter in the lesson was a few lines long and had six messages. Here you turn it into a real classifier, which learns from any list of texts with their labels and works with as many categories as you like. Inside there are only counts and logarithms.

Watch out for two traps from the lesson. A word never seen in a category would have probability zero and wipe out everything else: you need smoothing. And in a long message the product of many small probabilities becomes zero for the computer: that is why you add logarithms.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 9
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Two dice.** What is the probability of getting at least one six when rolling two dice? Work it out, then check it with a simulation. *Hint: it is easier to compute the probability of getting none.*
2. **The fraud check.** One fraud every 500 payments, the model catches 80% of them and is wrong on 2% of the regular ones. If a payment is flagged, how likely is it to be fraud? *Hint: reuse the function `bayes`, but first try counting over 10,000 payments.*
3. **Is it worth it?** A company pays 0.02 euros per call for an LLM that solves the problem 90% of the time. When it fails, a person steps in and costs 3 euros. What is the average cost per request? And with a 0.10 euro model that succeeds 97% of the time? *Hint: it is an expected value.*
4. **The words that matter.** Use the code of step 5 on at least twenty messages you wrote. Which five words push most towards spam? *Hint: sort the words by $\log P(\text{word} \mid \text{spam}) - \log P(\text{word} \mid \text{normal})$.*

**Done when** you can explain to a friend, without formulas, why a positive test can mean "you are probably healthy", and your filter classifies at least 8 new messages out of 10 correctly.

## Check your understanding

**1. A test catches 99% of ill people and is wrong on 1% of healthy ones. The disease affects 1 person in 10,000. You test positive: how likely are you to be ill?**

- **A.** About 99%
- **B.** About 50%
- **C.** About 1%

<details>
<summary>Answer</summary>

**C.** Among 10,000 people only one is ill, but among the 9,999 healthy ones the test is wrong about 100 times. There are about 101 positives, and only one is ill.

</details>

**2. You flip a fair coin and get heads five times in a row. How likely is heads on the sixth flip?**

- **A.** Less than 50%, because tails is due
- **B.** 50%
- **C.** More than 50%, because it is a lucky streak

<details>
<summary>Answer</summary>

**B.** The flips are independent: the coin does not remember what happened before.

</details>

**3. What does choosing parameters by maximum likelihood mean?**

- **A.** Choosing the parameters that make the observed data most probable
- **B.** Choosing the simplest parameters
- **C.** Choosing the parameters that always give probability 1

<details>
<summary>Answer</summary>

**A.** With 7 heads in 10 flips, the value that makes those flips most probable is p = 0.7.

</details>

**4. In naive Bayes, why is 1 added to the count of every word?**

- **A.** To make the calculation faster
- **B.** To make probabilities add up to 2
- **C.** Because a word never seen in a category would, on its own, wipe out the whole product

<details>
<summary>Answer</summary>

**C.** A probability of zero times anything is zero. Smoothing always leaves a small chance.

</details>

**5. In a normal distribution with mean 100 and standard deviation 15, where do about 95% of values lie?**

- **A.** Between 70 and 130
- **B.** Between 85 and 115
- **C.** Between 95 and 105

<details>
<summary>Answer</summary>

**A.** About 95% lies within two standard deviations of the mean: 100 ± 30.

</details>

## Go deeper

- [Seeing Theory (interactive)](https://seeing-theory.brown.edu/)
- [3Blue1Brown: Bayes theorem](https://www.3blue1brown.com/lessons/bayes-theorem)
- [Introduction to Probability, Blitzstein and Hwang (free online)](https://projects.iq.harvard.edu/stat110/home)

---

[← 8. Derivatives, gradients and the chain rule](../08-derivatives-chain-rule/README.md) &nbsp;·&nbsp; [10. Statistics: telling a real result from luck →](../10-statistics-for-ml/README.md)
