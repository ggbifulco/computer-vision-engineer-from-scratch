[Computer Vision Engineer from scratch](../../../README.md) / [Neural networks from scratch](../README.md)

# Functions, exponentials and logarithms

What a function is, why things that double fool us, what logarithms are for, and how a model turns scores into probabilities.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 120 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/07-functions-exp-log/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/functions-exp-log)

## Why you need it

When you ask a chatbot something, the model does not pick a word straight away. It gives a score to each of the tens of thousands of words it knows, for example 2 to "cat", 1 to "dog" and −1 to "fish". Then it turns those scores into percentages: cat 71%, dog 26%, fish 4%. Only then does it choose one.

**How do you go from arbitrary scores, even negative ones, to percentages that add up to 100?** The answer uses three tools you will find in almost every machine learning formula: functions, exponentials and logarithms.

You may have met them at school and remember them as rules to learn by heart. Here we start again from the reason they exist:

- a **function** is a way of saying "give me this and I will give you that". An artificial intelligence model is a function, only a very large one;
- an **exponential** describes things that multiply: bank interest, an epidemic, a sheet of paper folded in two;
- a **logarithm** goes the other way, and makes numbers that are too large or too small manageable.

You will also see a very concrete problem. Try to compute the probability of a 200-word text in the most obvious way and the computer answers **zero**. Not because of a bug: the number is so small that it cannot be represented. Logarithms fix it in one line.

All you need is the lesson on vectors. By the end you will have written the **softmax**, the function that turns scores into probabilities and sits at the end of almost every model you will meet, including the GPT you will build in the next module.

## How it works

### What a function is

A taxi ride costs a fixed 3 euros plus 1.50 euros per kilometre. For 2 km you pay 6 euros, for 10 km you pay 18. Each distance has one price, and only one. This correspondence is a **function**, and it is written like this:

$$
f(x) = 3 + 1.5\,x
$$

$f$ is the name of the function, $x$ is what you put in (the kilometres) and $f(x)$, read "f of x", is what you get out (the price). $f(2) = 6$ means "if the input is 2, the output is 6". It is the same thing as a function in Python: `def f(x): return 3 + 1.5 * x`.

A function can have several inputs: the price of a house depends on its size, floor and area. It can also have several outputs. A model that recognises animals takes thousands of numbers (the pixels) and returns three (the scores for cat, dog and fish). The sizes change, but the idea does not: **something goes in, something comes out, and the same input always gives the same output**.

### Reading a graph

The quickest way to understand a function is to draw it. Put the inputs on the horizontal axis, the outputs on the vertical one, and mark a point for each input. For the taxi the points fall on a straight line:

![The price of the taxi as the kilometres change](figures/slope.en.svg)

*Two more kilometres always cost 3 euros more, wherever you start.*

You can see both numbers of the formula in the drawing:

- **3** is where the line starts, the price at 0 km. In machine learning it is called the **bias**;
- **1.5** is the **slope**: how much the price goes up for each extra kilometre. You get it by dividing how far you rise by how far you move, $3 / 2 = 1.5$. In machine learning it is called a **weight**.

If the slope is positive the line goes up, if it is negative it goes down, if it is zero the line is flat. Remember this word, because the next lesson is all about slopes.

A layer of a neural network does the same with many numbers at once, $X W + \mathbf{b}$: the matrix plays the part of the slope, the vector $\mathbf{b}$ that of the starting point.

### Putting one function inside another

Today the taxi gives a 20% discount. The discounted price is another function, $g(x) = 0.8\,x$. To know what you pay for 10 km you apply $f$ first and then $g$:

$$
g(f(10)) = g(18) = 14.4
$$

This is called **composition**: the output of one function becomes the input of the next. As with matrices, you read it from the inside out, and order matters. $f(g(10))$ means "discount the kilometres, then work out the price" and gives 15, not 14.4.

A deep learning model is just this: tens or hundreds of simple functions, one inside another. "Deep" means there are many. The **chain rule**, which you will see in the next lesson, tells you how a change in the first function carries through to the last.

### Things that multiply: the exponential

Take a sheet of paper a tenth of a millimetre thick and fold it in two. The thickness doubles: 0.2 mm. Fold it again: 0.4 mm. If you could keep going, after how many folds would it reach the Moon?

Each fold multiplies the previous thickness by 2. After $n$ folds you have multiplied by 2 a number $n$ of times, which is written:

$$
\text{thickness}(n) = 0.1 \cdot 2^n \text{ mm}
$$

The number 2 is called the **base**, the $n$ at the top is the **exponent**. A function whose input sits in the exponent is an **exponential function**.

The answer is 42. After 10 folds you are at 10 centimetres, after 20 at 105 metres, after 42 you have passed the 384,000 km between us and the Moon. Almost everyone guesses a much larger number, because we are used to things that grow by *adding* something, like the price of the taxi. Things that grow by *multiplying* seem to stand still for a while, then explode:

![A line, a square and an exponential compared](figures/growth.en.svg)

*Up to x = 5 the three curves look similar. Then the exponential leaves the others behind.*

A few rules of exponents will come up often. There is no need to memorise them, because you can work them out by counting multiplications:

- $2^3 \cdot 2^4 = 2^{7}$: three multiplications by 2 plus another four make seven;
- $2^0 = 1$: if you have not folded the sheet yet, the thickness is the original one, multiplied by 1;
- $2^{-1} = \frac{1}{2}$: a negative exponent means going back, that is dividing. So $2^{-3} = \frac{1}{8}$.

The last rule has an important consequence: **an exponential is never negative and never zero**. If the exponent is very negative the result becomes tiny, but it stays positive. We will need this to turn negative scores into percentages.

### The number e

In almost every formula the base is not 2 but a number written $e$, worth about 2.718. It looks odd, but it comes from a simple question.

You deposit 1 euro in an extremely generous bank that pays 100% interest a year. After a year you have 2 euros. What if the bank gave you 50% every six months? After six months you would have 1.50, and after a year $1.50 \cdot 1.50 = 2.25$ euros: more, because interest earns interest too. With one payment a month you reach 2.61, with one a day 2.71. As payments become more frequent the result grows less and less and approaches a precise limit:

$$
e = 2.71828\ldots
$$

So $e$ is the result of **continuous** growth, where every instant adds something in proportion to what is already there. The function $e^x$ is also written $\exp(x)$, and it is the one you find in every library. It was chosen as the base for a practical reason: its slope at each point equals its value, which makes calculations much simpler. You will see it with your own eyes in the next lesson.

### The logarithm: the question in reverse

The exponential answers: "if I fold 10 times, how thick does it get?". The **logarithm** answers the opposite question: "**how many times** must I fold to reach a certain thickness?".

$$
2^3 = 8 \quad\Longleftrightarrow\quad \log_2(8) = 3
$$

You read it "logarithm base 2 of 8", and it is 3 because you have to multiply by 2 three times. More examples:

- $\log_{10}(1000) = 3$, because $10 \cdot 10 \cdot 10 = 1000$. In base 10, the logarithm tells you roughly how many digits a number has;
- $\log_2(1) = 0$, because to reach 1 you do not have to multiply even once;
- $\log_2(\frac{1}{4}) = -2$, because to reach a quarter you have to divide by 2 twice.

When the base is $e$ it is called the **natural logarithm** and written $\ln$. Beware: in code and in machine learning papers people simply write `log`, and almost always mean the natural one.

Exponential and logarithm cancel each other out, like "double" and "halve": $\ln(e^x) = x$. That is why their graphs are mirror images.

![The graphs of the exponential and the logarithm](figures/mirror.en.svg)

*The exponential goes through (0, 1), the logarithm through (1, 0). The dashed line is the mirror.*

The graph shows two things. The logarithm grows more and more slowly: to go from 1 to 2 vertically you have to travel much further horizontally. Also, it exists only for positive numbers and, near zero, it plunges downwards. No amount of multiplying by 2 can give a result of zero, so $\log(0)$ does not exist.

### The superpower of logarithms: products become sums

Multiplying by 8 and then by 4 means doubling 3 times and then 2 more: 5 in all. As a formula:

$$
\log(a \cdot b) = \log(a) + \log(b)
$$

Two more rules follow from the same idea:

$$
\log\left(\frac{a}{b}\right) = \log(a) - \log(b) \qquad\qquad \log(a^n) = n \cdot \log(a)
$$

The first rule is why logarithms are everywhere in machine learning. A language model gives each word a probability, and the probability of a whole text is the **product** of them all. If each word has probability 0.01, a text of 200 words has probability $0.01^{200} = 10^{-400}$: a zero, a decimal point and another 399 zeros before you reach a 1. The smallest number a computer can normally represent is about $10^{-324}$, so everything below that becomes 0. This problem is called **underflow**.

With logarithms the product becomes a sum: $200 \cdot \ln(0.01) \approx -921$. That is a perfectly ordinary number. And since the logarithm always grows, the text with the highest probability is also the one with the highest logarithm: when comparing two texts you lose nothing.

### The logarithmic scale

Back to the sheet of paper: let's draw its thickness at each fold. On a normal graph you only see the last part, because everything before it is squashed onto zero. If instead each tick on the vertical axis **multiplies** by 100 rather than adding a fixed amount, the exponential becomes a straight line:

![The same exponential on a normal and on a logarithmic axis](figures/logscale.en.svg)

*Same data, two different axes. On the right you can read the small values too.*

This is called a **logarithmic scale**. You will find it in loss charts, in those showing how models improve with more data, and when you look for the right learning rate by trying 0.1, 0.01 and 0.001. Before interpreting a chart, always check its scale: a straight line on a logarithmic scale is exponential growth.

### Three functions that give networks their power

In the lesson on linear algebra you saw that a hundred matrices in a row are worth just one. To escape this limit, after each matrix you apply to every number a function that is **not a straight line**. It is called an **activation function**. The three best known are these:

$$
\text{ReLU}(x) = \max(0, x) \qquad \sigma(x) = \frac{1}{1 + e^{-x}} \qquad \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

![The graphs of ReLU, sigmoid and tanh](figures/activations.en.svg)

*Three ways to bend a line. Note that the vertical axes have different scales.*

- **ReLU** lets positive numbers through and turns negative ones into zero. It is the simplest, and one of the most widely used.
- The **sigmoid** squeezes any number between 0 and 1. At $x = 0$ it gives 0.5, for large $x$ it approaches 1, for very negative $x$ it approaches 0. It is perfect for yes/no questions: "how likely is this email to be spam?".
- **tanh** has the same shape, but goes from −1 to 1.

To get a feel for the sigmoid, try easy numbers. If $x$ is very large, $e^{-x}$ is almost zero and you are left with $\frac{1}{1 + 0} = 1$. If $x = 0$, $e^0 = 1$ and you are left with $\frac{1}{1 + 1} = 0.5$.

### Softmax: from scores to probabilities

We are back to the opening question. The model gave 2 to "cat", 1 to "dog" and −1 to "fish". Scores like these are called **logits**: they can be negative and do not add up to anything in particular. We want probabilities, that is positive numbers that add up to 1.

It takes two moves:

1. **Make everything positive**, with the exponential. $e^2 \approx 7.39$, $e^1 \approx 2.72$, $e^{-1} \approx 0.37$. The order stays the same and there are no negative numbers left.
2. **Divide by the total**, which is $10.48$. You get 0.705, 0.259 and 0.035: they add up to 1, apart from rounding.

This is the **softmax**. The score of class $i$ is written $z_i$:

$$
\text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

Why not divide the scores directly by their sum? Because it fails with negative numbers: $2 + 1 - 1 = 2$, and "fish" would have probability $-0.5$, which means nothing.

Softmax has a useful property: **only the differences between scores matter**. Add 1000 to all of them and the probabilities do not change, because $e^{z + 1000} = e^z \cdot e^{1000}$ and the factor $e^{1000}$ appears both above and below the fraction. This will be handy in the code.

### Temperature

When you use an LLM you often find a parameter called `temperature`. It is simply a number $T$ that the scores are divided by before the softmax:

$$
p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}
$$

If $T$ is below 1 the differences between scores grow, and the favourite word takes almost everything. If $T$ is above 1 the differences shrink, and less likely words get a chance too:

![The probabilities of cat, dog and fish at three temperatures](figures/temperature.en.svg)

*Same scores (2, 1 and −1), three temperatures. The lower it is, the more the model bets on the favourite.*

With a low temperature answers are predictable, which helps when you extract data from a document. With a high one they are more varied, which helps when you look for ideas. A chatbot's "creativity" is, in the end, a division.

## Build it

Let's go through the same examples in Python. The first parts use only the standard library, the last ones NumPy.

### Step 1: functions and composition

A mathematical function becomes a `def`, and composing two functions means writing one call inside the other.

```python
def taxi(km):
    return 3 + 1.5 * km               # 3 euros to start, 1.50 for each km

def discount(price):
    return 0.8 * price                # 20% off

for km in (0, 2, 10):
    print(km, "km:", taxi(km), "euros, with discount", round(discount(taxi(km)), 2))
print("other order:", taxi(discount(10)))
```
```text
0 km: 3.0 euros, with discount 2.4
2 km: 6.0 euros, with discount 4.8
10 km: 18.0 euros, with discount 14.4
other order: 15.0
```

Swapping the order changes the price for 10 km from 14.40 to 15 euros.

### Step 2: exponential growth and the number e

In Python powers are written `**`. The second loop redoes the bank reasoning: if interest is paid $n$ times a year, each time you multiply by $1 + \frac{1}{n}$.

```python
thickness = 0.1                       # a sheet of paper, in millimetres
for folds in (1, 5, 10, 20, 42):
    print(f"{folds:2d} folds: {thickness * 2 ** folds / 1000:,.4f} m")

for times in (1, 12, 365, 1_000_000):
    print(f"interest added {times:>9,} times a year: 1 euro becomes {(1 + 1 / times) ** times:.5f}")
```
```text
 1 folds: 0.0002 m
 5 folds: 0.0032 m
10 folds: 0.1024 m
20 folds: 104.8576 m
42 folds: 439,804,651.1104 m
interest added         1 times a year: 1 euro becomes 2.00000
interest added        12 times a year: 1 euro becomes 2.61304
interest added       365 times a year: 1 euro becomes 2.71457
interest added 1,000,000 times a year: 1 euro becomes 2.71828
```

With 42 folds you reach about 440 million metres, that is 440,000 km: the Moon is behind us. And with a million payments the initial euro becomes 2.71828, the number $e$.

### Step 3: logarithms

`math.log` is the natural logarithm. For the other common bases there are `math.log2` and `math.log10`. In the last line the logarithm answers the question about the Moon: divide the distance (384,400,000 metres) by the thickness of the sheet (0.0001 metres) and ask how many doublings that takes. `math.ceil` rounds up.

```python
import math

print("log2(8) =", math.log2(8))
print("log10(1000) =", math.log10(1000))
print("ln(3 * 5)   =", round(math.log(3 * 5), 4))
print("ln 3 + ln 5 =", round(math.log(3) + math.log(5), 4))
print("folds to reach the Moon:", math.ceil(math.log2(384_400_000 / 0.0001)))
```
```text
log2(8) = 3.0
log10(1000) = 3.0
ln(3 * 5)   = 2.7081
ln 3 + ln 5 = 2.7081
folds to reach the Moon: 42
```

### Step 4: the product that becomes zero

Two hundred words, each with probability 1%. We compute the total probability in both ways: multiplying, and adding logarithms.

```python
probabilities = [0.01] * 200          # 200 words, each with probability 1%

product = 1.0
for p in probabilities:
    product *= p
log_sum = sum(math.log(p) for p in probabilities)
print("product:", product)
print("sum of logs:", round(log_sum, 2), "  that is 10 to the power", round(log_sum / math.log(10)))
```
```text
product: 0.0
sum of logs: -921.03   that is 10 to the power -400
```

The first result is zero: all information is lost, and two different texts would look the same. The second is −921.03. Dividing it by $\ln(10)$ switches to base 10, and gives back the right exponent: $10^{-400}$.

### Step 5: activation functions

NumPy functions work on a whole array, without loops. `np.maximum(0, x)` compares each element with zero and keeps the larger of the two.

```python
import numpy as np

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

x = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])
print("relu   ", relu(x))
print("sigmoid", sigmoid(x).round(3))
print("tanh   ", np.tanh(x).round(3))
```
```text
relu    [0. 0. 0. 1. 4.]
sigmoid [0.018 0.269 0.5   0.731 0.982]
tanh    [-0.999 -0.762  0.     0.762  0.999]
```

Compare the rows with the graphs: ReLU sets negatives to zero, the sigmoid starts near 0 and ends near 1, tanh goes from −1 to 1 and is symmetric.

### Step 6: softmax, written properly

There is a trap. `np.exp(1000)` is such a large number that the computer answers `inf`, infinity, and dividing infinity by infinity gives `nan` ("not a number"). This is **overflow**, the opposite of underflow. The solution uses the property we saw: only differences matter, so we can subtract the highest score from all of them. After that the maximum is 0 and $e^0 = 1$: no number can explode any more.

```python
def softmax(scores, temperature=1.0):
    z = np.asarray(scores, dtype=float) / temperature
    z = z - z.max()                   # same result, but exp() can no longer overflow
    e = np.exp(z)
    return e / e.sum()

scores = [2.0, 1.0, -1.0]             # cat, dog, fish
for t in (0.5, 1.0, 3.0):
    print(f"temperature {t}:", softmax(scores, t).round(3))
print("huge scores:", softmax([1002.0, 1001.0, 999.0]).round(3))
```
```text
temperature 0.5: [0.879 0.119 0.002]
temperature 1.0: [0.705 0.259 0.035]
temperature 3.0: [0.48  0.344 0.176]
huge scores: [0.705 0.259 0.035]
```

The line with temperature 1 is the one we worked out by hand. In the last one, the scores 1002, 1001 and 999 have the same differences as 2, 1 and −1, and they do give the same probabilities. Without the subtraction we would have got three `nan`.

Run it: `python learn.py run 7`.

## In production

### Always work with logarithms

In real code probabilities hardly ever appear: people use their logarithms, called **log-probabilities** or *logprobs*. Several LLM APIs can return them with the answer. A logprob close to 0 means the model was almost certain of that word ($e^0 = 1$), one of −5 means it gave it less than 1% ($e^{-5} \approx 0.007$). Add them up and you get the logprob of the whole sentence, which you can use to decide which answers to double-check.

### log-softmax and logsumexp

If you need the logarithm of a softmax, do not compute the softmax first and the logarithm after: a tiny probability would be rounded to zero and $\log(0)$ would give minus infinity. Simplify the formula first:

$$
\log \text{softmax}(\mathbf{z})_i = z_i - \log \sum_j e^{z_j}
$$

The second piece has a name, *logsumexp*, and a stable version in every library: `scipy.special.logsumexp`, `torch.logsumexp`, `torch.log_softmax`. In the exercise you will write it yourself.

### float32, float16 and the limits of numbers

Python uses 64-bit numbers, which go up to about $10^{308}$. Neural networks use 32-bit or 16-bit numbers to save memory. In `float16` the maximum is 65,504, and $e^{12}$ is already too large: an overflow you never see in your experiments can show up as soon as you move to the GPU. It is one of the reasons a training run stops with a `nan` loss.

### Look for the learning rate on a logarithmic scale

When you have to pick a value and do not even know its order of magnitude, do not try 0.1, 0.2, 0.3. Try 0.1, 0.01, 0.001, 0.0001: equal steps on a logarithmic scale. In NumPy, `np.logspace(-4, -1, 4)` generates them.

## Where it breaks

**You take the logarithm of zero.** `np.log(0)` returns `-inf` with a warning, `math.log(0)` raises an error. It happens when a probability was rounded to zero. Do not fix it by adding some random tiny number: work directly with logits and `log_softmax`.

**You apply softmax twice.** Many loss functions, such as PyTorch's `CrossEntropyLoss`, already include it. If you apply it as well the probabilities flatten out, the model learns slowly and no error appears.

**You mix up bases.** `np.log` is base $e$, `np.log2` base 2, and on a calculator the "log" key is usually base 10. If a result is always off by the same factor, about 0.693 or 2.303, you used the wrong base.

**You take the softmax along the wrong axis.** With a batch of shape `(32, 3)`, 32 examples and 3 classes, each row must add up to 1, so you need `axis=-1`. If you sum along axis 0, the 32 examples compete with one another. Always check with `p.sum(axis=-1)`.

**You set the temperature to zero.** You cannot divide by zero. APIs that accept `temperature=0` actually use a special case: they always pick the word with the highest score.

**You underestimate exponential growth.** If each call to an agent triggers three more, after five levels that is 243 calls, and after ten almost 60,000. Always set an explicit limit.

## Key terms

| Term | What it means |
|---|---|
| Function | A rule that gives each input exactly one output |
| Slope | How much the output changes when the input goes up by 1 |
| Bias | The value a function starts from when the input is zero |
| Composition | Using the output of one function as the input of another |
| Exponential | A function that multiplies by the same number at each step |
| Number e | About 2.718: the most common base for exponentials and logarithms |
| Logarithm | How many times you must multiply the base to reach a number |
| Logarithmic scale | An axis where each tick multiplies instead of adding |
| Underflow | A number so small that the computer rounds it to zero |
| Overflow | A number so large that the computer treats it as infinity |
| Activation function | The non-linear function applied after each matrix in a neural network |
| Logit | The raw score a model gives to a class or a word |
| Softmax | The function that turns logits into probabilities |
| Temperature | The number logits are divided by, to make the choice more predictable or more varied |

## Exercise: Softmax and sigmoid that survive any number

In the lesson you saw that `np.exp(1000)` gives infinity, and that from there on every result becomes `nan`. Here you write four functions that also work with huge numbers: the sigmoid, the logarithm of a sum of exponentials, the logarithm of the softmax, and the softmax with temperature.

Start from `logsumexp`: take the largest value out, and what is left inside the exponential can no longer explode. The other two softmax functions take one line each if you reuse it. The tests try ordinary numbers, numbers such as 1,000 and −1,000, and matrices with one row per example.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 7
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **In your head.** What are $\log_2(64)$, $\log_{10}(0.001)$ and $\ln(e^5)$? *Hint: for each one ask "how many times do I multiply, or divide, by the base?".*
2. **When does it double?** An investment earns 5% a year. After how many years does it double? Find the answer with a `while` loop, then with a logarithm. *Hint: look for $n$ such that $1.05^n = 2$, then take the logarithm of both sides.*
3. **Softmax by hand.** Work out the softmax of $[0, 0, 0]$ and of $[1, 0]$ with a calculator, then compare with your function. What do you notice in the first case? *Hint: $e^0 = 1$.*
4. **Temperature in action.** Pick 5 words and give each a score. Draw 1,000 words with `rng.choice(words, p=softmax(scores, t))` for $T$ equal to 0.3, 1 and 2, and count how often each comes up. *Hint: to count, use `collections.Counter`.*

**Done when** you can explain in your own words why logarithms are added instead of probabilities being multiplied, and you have a table of the counts for the three temperatures.

## Check your understanding

**1. In f(x) = 3 + 1.5x, what does 1.5 tell you?**

- **A.** The value of the function when x is 0
- **B.** How much the result grows when x goes up by 1
- **C.** The largest value of the function

<details>
<summary>Answer</summary>

**B.** It is the slope of the line. The value at x = 0 is the other number, 3.

</details>

**2. What is log₂(32)?**

- **A.** 5
- **B.** 16
- **C.** 64

<details>
<summary>Answer</summary>

**A.** The logarithm answers: how many times must I multiply by 2, starting from 1, to reach 32? Five: 2, 4, 8, 16, 32.

</details>

**3. Why add the logarithms of probabilities instead of multiplying the probabilities?**

- **A.** Because the result is more accurate than a probability
- **B.** Because the product of many small numbers gets so small that the computer rounds it to zero
- **C.** Because logarithms are always positive

<details>
<summary>Answer</summary>

**B.** It is called underflow. The logarithm turns the product into a sum, which stays a manageable number.

</details>

**4. You add 10 to every score and recompute the softmax. What happens?**

- **A.** Every probability goes up
- **B.** The most likely class gets close to 1
- **C.** Nothing: the probabilities stay the same

<details>
<summary>Answer</summary>

**C.** Only the differences between scores matter. That is why you can subtract the maximum before taking the exponential.

</details>

**5. You want an LLM to give more predictable answers. What do you do to the temperature?**

- **A.** Lower it
- **B.** Raise it
- **C.** It is unrelated

<details>
<summary>Answer</summary>

**A.** Dividing the scores by a number below 1 widens the differences, so the favourite word takes almost all the probability.

</details>

## Go deeper

- [3Blue1Brown: Logarithm fundamentals](https://www.3blue1brown.com/lessons/ldm-logarithms)
- [Khan Academy: Exponential and logarithmic functions](https://www.khanacademy.org/math/algebra2/x2ec2f6f830c9fb89:logs)
- [NumPy: Mathematical functions](https://numpy.org/doc/stable/reference/routines.math.html)

---

[← 6. Git, environments and tests: working without fear of breaking everything](../../01-the-basics-of-images/06-git-testing/README.md) &nbsp;·&nbsp; [8. Derivatives, gradients and the chain rule →](../08-derivatives-chain-rule/README.md)
