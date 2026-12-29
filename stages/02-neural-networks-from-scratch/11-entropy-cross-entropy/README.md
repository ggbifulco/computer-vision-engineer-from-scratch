[Computer Vision Engineer from scratch](../../../README.md) / [Neural networks from scratch](../README.md)

# Entropy and cross-entropy: measuring surprise

How much an event surprises us, how uncertain a situation is, and what wrong predictions cost. This is where the loss used to train almost every model comes from.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 130 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/11-entropy-cross-entropy/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/entropy-cross-entropy)

## Why you need it

Two weather apps. The first says "rain tomorrow, 90%", the second "rain tomorrow, 60%". The next day it rains. Both were right, but the first deserved more points. And if it had not rained? The first would have been wrong in a much worse way, because it was almost certain.

**How do you grade a prediction made of probabilities?** Counting right answers is not enough: "90%" and "60%" come out the same. You need a grade that takes confidence into account. It must reward being sure and right, and punish hard being sure and wrong.

This grade exists, it is called **cross-entropy**, and it is the loss used to train almost every classifier and **all** the best-known language models. When you read that an LLM "learns to predict the next word", this is the number it tries to lower.

Its formula is very short, but taken as it is it seems to fall from the sky. In fact it comes from a very concrete idea, dating back to the 1940s and to a problem in telecommunications: how many signals does it take to transmit a message? Claude Shannon's answer became **information theory**, and it starts from a word we all use: *surprise*.

In this lesson you will see:

- how to measure the surprise of an event;
- what **entropy** is: the average surprise;
- what happens when your predictions do not match reality: **cross-entropy** and **KL divergence**;
- why this is the right loss for a classifier, and why its gradient is surprisingly simple;
- what **perplexity** is, the number used to compare language models.

You need the lessons on logarithms, probability and derivatives.

## How it works

### Measuring surprise

A friend tells you: "the sun rose this morning". You have learned nothing. They tell you: "it snowed in July". Now they have told you something. **The less likely an event, the more information it carries.**

We want a number that measures this surprise. It must satisfy three reasonable conditions:

- a certain event, with probability 1, has surprise 0;
- the lower the probability, the higher the surprise;
- the surprise of two independent events is the **sum** of the two surprises. If you get heads and then heads, you were surprised twice.

The last condition is the decisive one. The probabilities of independent events *multiply*, while surprises must *add*. You already know the one function that turns products into sums: the logarithm. The surprise of an event with probability $p$ is:

$$
I(p) = \log_2 \frac{1}{p} = -\log_2 p
$$

With base 2, the unit is the **bit**. One bit is the surprise of a fair coin, $\log_2 2 = 1$. A card of hearts, probability $\frac{1}{4}$, is worth 2 bits. A one-in-a-thousand event, about 10 bits.

![Surprise as a function of probability](figures/surprise.en.svg)

*Near 1 the surprise is almost zero. As the probability approaches zero, it grows without limit.*

There is another way to read these bits: they are the **yes/no questions** you need to find out what happened. To guess the suit of a card two are enough: "is it red?", then "is it hearts?". Two questions, two bits.

### Entropy: the average surprise

A single event has a surprise. A whole situation, such as "what will the weather be tomorrow", has an **average** surprise: multiply the surprise of each outcome by its probability and add up. It is an expected value, and it is called **entropy**:

$$
H(p) = \sum_i p_i \log_2 \frac{1}{p_i} = -\sum_i p_i \log_2 p_i
$$

With a fair coin you get $0.5 \cdot 1 + 0.5 \cdot 1 = 1$ bit. With a rigged coin that lands heads 9 times out of 10, you get:

$$
0.9 \cdot 0.152 + 0.1 \cdot 3.322 \approx 0.47 \text{ bits}
$$

That is less than half. When tails comes up the surprise is large, but it rarely does. Almost always you get heads, and you were expecting it.

![The entropy of a coin as the probability of heads changes](figures/coin.en.svg)

*Entropy is highest when everything is equally likely, and zero when the outcome is certain.*

So entropy measures how **uncertain** a situation is, that is how hard to predict. With $K$ possibilities the highest value is $\log_2 K$, reached when they are all equally likely. A fair die has entropy $\log_2 6 \approx 2.58$ bits.

### A code that saves messages

Why "measure" information? Here is the problem where it all began. A mountain weather station transmits the weather every day using only 0s and 1s. There are four possibilities, so two digits will do: 00, 01, 10, 11. Two bits a day.

Suppose, though, that it is sunny one day in two, cloudy one in four, rainy and snowy one in eight each. It pays to give a **short** code to what happens often and a long one to what happens rarely:

![A code that gives short words to frequent events](figures/code.en.svg)

*Read one bit at a time: at each 0 you reach an answer, at each 1 you go on. There is never any ambiguity.*

How many bits do you need on average?

$$
\tfrac{1}{2} \cdot 1 + \tfrac{1}{4} \cdot 2 + \tfrac{1}{8} \cdot 3 + \tfrac{1}{8} \cdot 3 = 1.75
$$

Less than 2. Now look at the lengths: 1, 2, 3 and 3 bits, which is exactly $\log_2 \frac{1}{p}$ of each event, its surprise. The average is the entropy. Shannon proved that **no code can go below the entropy**: it is the smallest number of bits needed to tell what happens. Compression formats such as ZIP rely on the same principle.

### Cross-entropy: using the wrong code

Now move the weather station to the desert, but forget to change the code. The code was designed for certain probabilities, call them $q$, but reality follows others, $p$. The events that really happen have frequency $p_i$ and length $\log_2 \frac{1}{q_i}$. On average you need:

$$
H(p, q) = \sum_i p_i \log_2 \frac{1}{q_i} = -\sum_i p_i \log_2 q_i
$$

This is the **cross-entropy**: the average surprise of someone who expects $q$ while reality is $p$. In the formula $p$ is outside the logarithm and $q$ inside. Outside is what **happens**, inside is what **you expected**.

In our case $q$ are the predictions of a model and $p$ is reality. The further the predictions are from reality, the higher the cross-entropy.

### KL divergence: the cost of being wrong

Not even a perfect model can bring cross-entropy to zero if reality is uncertain: a die stays unpredictable for everyone. The minimum is the entropy $H(p)$. What you pay on top, because of wrong predictions, is called **KL divergence** (after Kullback and Leibler):

$$
D_{KL}(p \,\|\, q) = H(p, q) - H(p) = \sum_i p_i \log_2 \frac{p_i}{q_i}
$$

![Three forecasts compared with reality](figures/forecasts.en.svg)

*A good forecaster wastes nothing. Someone who expects snow in a sunny place wastes almost one bit a day.*

KL divergence is never negative, and is zero only if $q$ is identical to $p$. Careful: it is not a true distance, because $D_{KL}(p\,\|\,q)$ and $D_{KL}(q\,\|\,p)$ are different in general. Expecting sun when it snows does not cost the same as expecting snow when it is sunny.

During training $p$ is fixed by the data, so $H(p)$ does not change. That is why **lowering cross-entropy and lowering KL divergence are the same thing**: either way you bring the model's predictions closer to reality.

### From the general formula to a classifier's loss

In a classification problem reality is simple: this photo is a cat, full stop. The distribution $p$ is 1 on the right class and 0 on all the others: $[1, 0, 0]$. This is called **one-hot** encoding. A single term survives in the sum, and cross-entropy becomes:

$$
\text{loss} = -\ln q_{\text{right}}
$$

That is all: **minus the logarithm of the probability the model gave to the right answer**. (Machine learning uses the natural logarithm instead of base 2. Only the unit changes, called the *nat*: 1 bit is about 0.69 nats.)

![The loss as a function of the probability given to the right answer](figures/loss.en.svg)

*Three examples: sure and right, no idea, sure and wrong.*

Read the curve again thinking of the two weather apps:

- if the model gives 0.96 to the right answer, the loss is 0.036: almost perfect;
- if it gives $\frac{1}{3}$ to each of the three classes, the loss is 1.1: "I do not know";
- if it gives 0.002 to the right answer, the loss is 6: it was sure, and it was wrong.

The grade we were looking for has exactly this shape.

### The same result, starting from maximum likelihood

In the lesson on probability you chose the parameters of a coin that made the observed flips most probable. Let's do the same with a classifier. The probability of getting every label right is the product of the probabilities given to the right answers. Take the logarithm, flip the sign and divide by the number of examples:

$$
-\frac{1}{n}\sum_{i=1}^{n} \ln q_{\text{right}}^{(i)}
$$

It is the average cross-entropy. **Minimising cross-entropy and maximising likelihood are the same thing.** Two different roads, one starting from codes and one from coins, lead to the same formula. That is a good sign: it means the choice is not arbitrary.

### The handiest gradient in machine learning

A model produces logits $\mathbf{z}$, the softmax turns them into probabilities $\mathbf{q}$, cross-entropy compares $\mathbf{q}$ with the right answer. To train it you need the derivative of the loss with respect to the logits. Use the simplified formula for the logarithm of the softmax:

$$
\text{loss} = -\ln q_{\text{right}} = -z_{\text{right}} + \ln \sum_j e^{z_j}
$$

Take the derivative with respect to any logit, $z_i$. The first piece gives $-1$ if $i$ is the right class, otherwise 0. The second needs the chain rule: the derivative of $\ln(u)$ is $\frac{1}{u}$, and that of $\sum_j e^{z_j}$ with respect to $z_i$ is $e^{z_i}$. Multiply them and you get $\frac{e^{z_i}}{\sum_j e^{z_j}}$, which is exactly the softmax $q_i$. All together:

$$
\frac{\partial\,\text{loss}}{\partial z_i} = q_i - p_i
$$

**Predicted probabilities minus right answer.** If the model gives 0.7 to "cat" and the answer is cat, the gradient on that logit is $0.7 - 1 = -0.3$: it must go up. If it gives 0.2 to "dog", it is $+0.2$: it must go down. The larger the error, the stronger the push.

This is no detail. In the lesson on derivatives you saw that the sigmoid, when it saturates, has a derivative close to zero. With squared error, a model that is sure and wrong would get a tiny correction just when it needs it most. With cross-entropy the logarithm cancels the effect of the exponential, and the correction stays at full strength.

### Perplexity

How do you tell whether a language model is any good? You make it read a text it has never seen and compute the average cross-entropy on the next word. The number you get, say 2.2, does not tell you much at a glance. So you take its exponential:

$$
\text{perplexity} = e^{H(p, q)}
$$

It reads intuitively: the model is as uncertain **as if it had to choose among that many equally likely words**. If it knows nothing and has a vocabulary of 9 words, perplexity is 9. If it were certain and always right, it would be 1.

![The perplexity of three small language models](figures/perplexity.en.svg)

*Three models on the same text, which you will write shortly. Looking at the previous word helps enormously.*

## Build it

### Step 1: surprise in bits

A one-line function and five events, from the certain to the very rare.

```python
import numpy as np

def surprise(p):
    return np.log2(1 / p)                 # in bits

events = {"certain": 1, "heads": 1/2, "a card of hearts": 1/4, "a six": 1/6, "one in a thousand": 1/1000}
for event, p in events.items():
    print(f"{event:18s} p = {p:.3f}   surprise {surprise(p):5.2f} bits")
```
```text
certain            p = 1.000   surprise  0.00 bits
heads              p = 0.500   surprise  1.00 bits
a card of hearts   p = 0.250   surprise  2.00 bits
a six              p = 0.167   surprise  2.58 bits
one in a thousand  p = 0.001   surprise  9.97 bits
```

### Step 2: entropy

`p[p > 0]` keeps only the probabilities above zero. An impossible event contributes nothing, but $\log_2 0$ does not exist and would ruin the whole calculation.

```python
def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]                          # what never happens adds nothing
    return -(p * np.log2(p)).sum()

print("fair coin       ", entropy([0.5, 0.5]))
print("rigged coin     ", entropy([0.9, 0.1]).round(3))
print("always heads    ", abs(entropy([1.0, 0.0])))
print("fair die        ", entropy(np.full(6, 1 / 6)).round(3))
print("weather, 4 kinds", entropy([1/2, 1/4, 1/8, 1/8]))
```
```text
fair coin        1.0
rigged coin      0.469
always heads     0.0
fair die         2.585
weather, 4 kinds 1.75
```

Fair coin 1 bit, rigged 0.47, always heads 0: the more predictable the outcome, the less entropy. For the weather you get 1.75, as worked out by hand.

### Step 3: the weather station's code

We send 10,000 days of messages with the variable-length code and count the bits used.

```python
rng = np.random.default_rng(0)
codes = {"sun": "0", "cloud": "10", "rain": "110", "snow": "111"}
days = rng.choice(list(codes), size=10_000, p=[1/2, 1/4, 1/8, 1/8])
message = "".join(codes[d] for d in days)
print("first days:", *days[:5], "->", "".join(codes[d] for d in days[:5]))
print("bits per day:", len(message) / len(days), "  with 2 fixed bits: 2.0")
```
```text
first days: cloud sun sun sun rain -> 10000110
bits per day: 1.7515   with 2 fixed bits: 2.0
```

On average you need 1.75 bits a day, against the 2 of the fixed code: 12.5% less, losing nothing. Try decoding `10000110` by following the tree in the drawing: you get cloud, sun, sun, sun, rain.

### Step 4: cross-entropy and KL divergence

We compare reality with three different forecasts.

```python
def cross_entropy(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    return -(p[p > 0] * np.log2(q[p > 0])).sum()

real = [1/2, 1/4, 1/8, 1/8]
forecasts = {"perfect": real, "all equal": [1/4] * 4, "expects snow": [1/8, 1/8, 1/4, 1/2]}
for name, forecast in forecasts.items():
    ce = cross_entropy(real, forecast)
    print(f"{name:13s} cross-entropy {ce:.3f}   wasted (KL) {ce - entropy(real):.3f}")
```
```text
perfect       cross-entropy 1.750   wasted (KL) 0.000
all equal     cross-entropy 2.000   wasted (KL) 0.250
expects snow  cross-entropy 2.625   wasted (KL) 0.875
```

The perfect forecast reaches the minimum, 1.75. The other two pay extra, and that extra is the KL divergence.

### Step 5: a classifier's loss

We start from logits, not from probabilities. `log_softmax` is the stable version you met in the lesson on logarithms. Writing `[np.arange(3), target]` takes, for each row, the value in the column of the right class.

```python
def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

logits = np.array([[4.0, 0.0, 0.0],       # sure, and right
                   [0.0, 0.0, 0.0],       # no idea
                   [0.0, 6.0, 0.0]])      # sure, and wrong
target = np.array([0, 0, 0])              # the right class is always the first

loss = -log_softmax(logits)[np.arange(3), target]
print("loss of each example:", loss.round(3), "  mean", loss.mean().round(3))
```
```text
loss of each example: [0.036 1.099 6.005]   mean 2.38
```

Look at the mean: 2.38. Among three examples, the one that is sure and wrong is worth 6 and alone outweighs the other two together.

### Step 6: the gradient, checked

We apply the rule "probabilities minus right answer" and compare it with the measurement made by moving one logit at a time, the technique from the lesson on derivatives. We divide by the number of examples because the loss is an average. `np.ndindex` walks through all the positions in the matrix.

```python
def mean_loss(z):
    return -log_softmax(z)[np.arange(len(z)), target].mean()

gradient = np.exp(log_softmax(logits))
gradient[np.arange(3), target] -= 1       # probabilities minus right answer
gradient /= len(logits)

h, measured = 1e-5, np.zeros_like(logits)
for i in np.ndindex(logits.shape):
    step = np.zeros_like(logits); step[i] = h
    measured[i] = (mean_loss(logits + step) - mean_loss(logits - step)) / (2 * h)
print("largest difference:", f"{np.abs(gradient - measured).max():.1e}")
print("gradient of the wrong answer:", gradient[2].round(3))
```
```text
largest difference: 7.6e-12
gradient of the wrong answer: [-0.333  0.332  0.001]
```

The largest difference is around $10^{-11}$: the formula is right. In the last line the first value is negative, so the logit of the right class must go up, and the second is positive: the one chosen by mistake must go down.

### Step 7: three small language models

The text contains 9 different words. The first model knows nothing and gives them all the same probability. The second knows how frequent each word is. The third, a **bigram**, looks at the previous word and counts what usually follows. `zip(words, words[1:])` creates the pairs of consecutive words.

```python
from collections import Counter

text = ("the cat sleeps on the sofa and the dog sleeps on the floor "
        "the cat eats and the dog eats and the cat sleeps ") * 3
words = text.split()
count, pairs = Counter(words), Counter(zip(words, words[1:]))
V = len(count)

models = {
    "all words equal":      lambda a, b: 1 / V,
    "word frequency":       lambda a, b: count[b] / len(words),
    "given the word before": lambda a, b: pairs[a, b] / count[a],
}
for name, model in models.items():
    loss = -np.mean([np.log(model(a, b)) for a, b in zip(words, words[1:])])
    print(f"{name:22s} cross-entropy {loss:.3f}   perplexity {np.exp(loss):.2f}")
```
```text
all words equal        cross-entropy 2.197   perplexity 9.00
word frequency         cross-entropy 2.036   perplexity 7.66
given the word before  cross-entropy 0.594   perplexity 1.81
```

It goes from 9 to 7.66 and then to 1.81: with the bigram the model is uncertain, on average, between fewer than two words. An LLM does the same job, but looks at thousands of previous words instead of one.

Here, though, we are cheating a little: we measure the models on the same text they used for counting. On a new text the bigram would meet pairs it had never seen, with probability zero and infinite perplexity. That is why the measurement is always made on text kept aside.

Run it: `python learn.py run 11`.

## In production

### Pass logits, not probabilities

In libraries the softmax is already inside the loss. In PyTorch you write:

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[4.0, 0.0, 0.0], [0.0, 6.0, 0.0]])
target = torch.tensor([0, 0])
loss = F.cross_entropy(logits, target)      # softmax + logarithm + mean, in a stable way
```

If you pass probabilities instead of logits, softmax is applied twice. The code runs, the loss goes down, but the model learns badly and you get no warning.

### The check that costs nothing

Before launching a long training run, look at the initial loss. With $K$ classes and a brand-new model it must be close to $\ln K$:

| Classes | Expected initial loss |
|--:|--:|
| 2 | 0.69 |
| 10 | 2.30 |
| 1,000 | 6.91 |
| 50,000 (the vocabulary of an LLM) | 10.82 |

If it starts at 25, the initial weights are too large or the labels are wrong. If after a thousand steps it is still stuck at $\ln K$, the model is learning nothing.

### Label smoothing

With one-hot labels the model is rewarded for pushing the probability of the right class ever closer to 1, forever. It becomes overconfident. **Label smoothing** uses 0.9 on the right class as the target and spreads the rest over the others. In PyTorch it is just `label_smoothing=0.1`.

### Distillation: learning from a larger model

A large model looking at the photo of a cat says "cat 85%, lynx 12%, dog 3%". Those percentages hold more information than the label "cat" alone, because they also say what resembles it. Train a small model to get close to that distribution, by minimising KL divergence, and it learns better than from labels alone. This is called **distillation**, and it is one of the ways to obtain small, capable models.

## Where it breaks

**You apply softmax before `cross_entropy`.** It is the most frequent mistake, and the sneakiest. If the last layer of your model is a softmax and then you use `F.cross_entropy`, remove the softmax.

**You take the logarithm of a probability rounded to zero.** The loss becomes `inf` or `nan`. Work on logits with `log_softmax`, instead of adding a $10^{-9}$ inside the logarithm.

**You swap $p$ and $q$.** $H(p, q)$ and $H(q, p)$ are different numbers. Reality goes outside the logarithm, the prediction inside.

**You compare losses computed in different ways.** A perplexity measured on words cannot be compared with one measured on word pieces or characters. And a loss in bits is higher than one in nats for the same model. Before saying a model is better, check that text, vocabulary and units are the same.

**You think a lower loss always means more right answers.** Loss and accuracy can move in opposite directions. If the model becomes very sure about a few mistakes, the loss goes up even if the number of right answers does not change. Look at both.

**You try to reach zero loss.** If the data contain real uncertainty, it is impossible: after "good" you can get "morning", but also "luck". A loss close to zero on data like that means the model has learned them by heart.

## Key terms

| Term | What it means |
|---|---|
| Information (surprise) | The logarithm of 1/p: the rarer an event, the higher it is |
| Bit | The unit with base-2 logarithms: one yes/no question |
| Nat | The same unit with natural logarithms; 1 bit is about 0.69 nats |
| Entropy | The average surprise: how hard an outcome is to predict |
| Cross-entropy | The average surprise of someone who expects q while reality is p |
| KL divergence | How much extra you pay, above the minimum, for predicting badly |
| One-hot | A vector with 1 on the right class and 0 on the others |
| Loss | The number that training tries to lower |
| Perplexity | The exponential of cross-entropy: how many words the model is hesitating between |
| Bigram | A model that predicts a word by looking only at the previous one |
| Label smoothing | Training with targets slightly less sharp than 0 and 1 |
| Distillation | Training a small model to imitate the probabilities of a large one |

## Exercise: Grading a forecaster

Write the measures seen in the lesson, from the simplest to the most widely used: the entropy of a distribution, the KL divergence between two distributions, the cross-entropy of a classifier and the perplexity of a language model.

There are two delicate cases. A probability equal to zero must not produce `nan`: if an event never happens it adds nothing to the result, while if it does happen and the model thought it impossible the divergence is infinite. And cross-entropy must start from logits, not from probabilities, so that it stays correct even with huge scores.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 11
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Twenty questions.** With twenty yes/no questions, among how many different objects can you find the right one, if each question halves the possibilities? *Hint: each question is worth one bit.*
2. **Grade the apps.** App A forecast rain at 90%, 80% and 70% on three days when it did rain. App B said 60%, 60% and 60%. Compute the average cross-entropy of each. Then add a fourth day with no rain, when A had said 95% and B 60%. Who wins now? *Hint: on the fourth day the right answer is "no rain", so A had given it 5%.*
3. **The entropy of your language.** Take a long text and compute the entropy of the distribution of its letters. Compare it with $\log_2 26$. *Hint: use `Counter`, and consider lowercase letters only.*
4. **A bigram that copes with new text.** Split a text in half. Count the pairs on the first part, with the smoothing from the lesson on probability, and measure perplexity on the second. *Hint: the formula is (count of the pair + 1) / (count of the word + vocabulary size).*

**Done when** you can explain why the loss of a model that knows nothing is $\ln K$, and your bigram gives a finite perplexity on a text it has never seen.

## Check your understanding

**1. Which of these events carries the most information?**

- **A.** The sun rises tomorrow
- **B.** You flip a coin and get heads
- **C.** Your lottery number is drawn

<details>
<summary>Answer</summary>

**C.** Information is surprise: the less likely an event, the more it tells you something new. The sun rising tells you nothing.

</details>

**2. Which coin has the highest entropy?**

- **A.** The fair one, 50-50
- **B.** The rigged one, 90-10
- **C.** The one that always lands heads

<details>
<summary>Answer</summary>

**A.** Entropy measures how hard the outcome is to predict. With the fair coin there is no way to guess better than chance.

</details>

**3. The cross-entropy between reality and a model's predictions can never be…**

- **A.** higher than the entropy of reality
- **B.** lower than the entropy of reality
- **C.** equal to the entropy of reality

<details>
<summary>Answer</summary>

**B.** Entropy is the lowest possible value, reached only by a perfect model. What you pay on top is the KL divergence.

</details>

**4. You have 10 classes and a brand-new model with random weights. What loss do you expect at the start of training?**

- **A.** 0
- **B.** About 2.3
- **C.** About 10

<details>
<summary>Answer</summary>

**B.** If the model knows nothing it gives about 1/10 to each class, and −ln(1/10) ≈ 2.30. If it starts much higher, something is wrong.

</details>

**5. A language model has a perplexity of 20. What does it mean?**

- **A.** It gets 20 words out of 100 wrong
- **B.** It knows 20 words
- **C.** On average it is as uncertain as if choosing among 20 equally likely words

<details>
<summary>Answer</summary>

**C.** Perplexity is the exponential of the cross-entropy. The lower it is, the better the model predicts the text.

</details>

## Go deeper

- [Christopher Olah: Visual Information Theory](https://colah.github.io/posts/2015-09-Visual-Information/)
- [3Blue1Brown: Solving Wordle using information theory](https://www.3blue1brown.com/lessons/wordle)
- [MacKay: Information Theory, Inference, and Learning Algorithms (free book)](https://www.inference.org.uk/itila/book.html)

---

[← 10. Statistics: telling a real result from luck](../10-statistics-for-ml/README.md) &nbsp;·&nbsp; [12. Backpropagation and autograd from scratch →](../12-gradients-autodiff/README.md)
