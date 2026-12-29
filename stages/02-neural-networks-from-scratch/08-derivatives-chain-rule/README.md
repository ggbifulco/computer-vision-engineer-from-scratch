[Computer Vision Engineer from scratch](../../../README.md) / [Neural networks from scratch](../README.md)

# Derivatives, gradients and the chain rule

How to measure the effect of a small change, and how to follow it through many functions in a row. It is the maths that lets a model learn.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/08-derivatives-chain-rule/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/derivatives-chain-rule)

## Why you need it

You are in the shower and the water is too cold. You turn the tap a millimetre towards hot and feel what happens. If the temperature goes up a little, you keep turning. If it climbs too fast, you go back. If nothing changes, you try the other tap.

**A model learns the same way.** Instead of taps it has weights, instead of temperature it has a number that measures how wrong it is, the **loss**. For each weight it asks the same question: "if I increase you by a tiny bit, does the error go up or down? And by how much?". Then it moves them all by a small step in the direction that lowers the error, and starts again.

The answer to that question is called a **derivative**. In the shower, two taps and a little patience are enough. A language model has billions of weights, so trying them one at a time would take centuries. You need a way to compute all the answers together, and it exists: it is called the **chain rule**.

In this lesson you will learn:

- what a derivative is, starting from something you know: the speed of a car;
- how to compute one, first by measuring it and then with rules;
- what changes when there are many inputs, and why the **gradient** points to the steepest climb;
- how the chain rule works, which lets you follow the effect of a change through many functions in a row.

At the end you will work out by hand how to correct the weights of a tiny neuron, and watch it learn. In the following lessons you will leave this job to the computer, but having done it once with your own hands you will know what happens when you write `loss.backward()`.

You need the lessons on vectors and on functions. In particular, remember that the **slope** of a line says how much the output rises when the input goes up by 1.

## How it works

### From average speed to speed at an instant

You drive 100 km in two hours: your average speed is 50 km/h. But the speedometer did not say 50 the whole way: on the motorway it said 120, at the traffic light 0. How can it know your speed **at this very moment**, if measuring a speed takes some distance?

The idea is to use a shorter and shorter interval. How far did you go in the last minute? In the last second? In the last tenth of a second? As the interval shrinks, the average approaches a precise value: the instantaneous speed.

The same works for any function. Take $f(x) = x^2$ and ask how steep it is at $x = 3$. It is a curve, so the slope changes from point to point. But we can take two nearby points, $x$ and $x + h$, and compute the slope of the line joining them:

$$
\text{slope} = \frac{f(x + h) - f(x)}{h}
$$

On top is how far you rise, below is how far you move. With $h = 2$ you get $\frac{25 - 9}{2} = 8$. With $h = 1$ you get $\frac{16 - 9}{1} = 7$. With $h = 0.1$ you get 6.1, with $h = 0.01$ you get 6.01. The result approaches **6**.

![The line through two points becomes the tangent](figures/tangent.en.svg)

*As the two points get closer, the line joining them ends up touching the curve at a single point: it becomes the tangent line.*

That 6 is the **derivative** of $f$ at the point 3. The full definition is:

$$
f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
$$

$\lim_{h \to 0}$ is read "limit as h goes to zero" and means: the value you approach by making $h$ smaller and smaller. You cannot set $h = 0$ directly, because you would divide by zero. $f'(x)$ is read "f prime of x". You will also see it written like this:

$$
f'(x) = \frac{df}{dx}
$$

This notation, "dee f by dee x", recalls where it comes from: a small change in $f$ divided by a small change in $x$.

### Reading a derivative

The derivative answers the shower question: **if I increase the input by a tiny amount, how much does the output change?** If $f'(3) = 6$, increasing $x$ by 0.01 raises the output by about $6 \cdot 0.01 = 0.06$. Check: $3.01^2 = 9.0601$, against 9.

Its sign and its size tell you all you need:

- **positive**: the function is going up. To bring it down, decrease $x$;
- **negative**: the function is going down. To bring it down further, increase $x$;
- **large**, positive or negative: a small change has a big effect;
- **zero**: the function is flat at that point.

The last case is the most interesting. At the top of a hill and at the bottom of a valley the ground is flat, so **at maximum and minimum points the derivative is zero**.

![A function and its derivative, one above the other](figures/function-and-derivative.en.svg)

*The function above, its derivative below. Where the first goes up the second is positive, where it is flat the second crosses zero.*

Be careful not to confuse the two graphs. The lower one does not say how large the function is, but how steep it is. At $x = 0$ the function is 0, but it is going down, and indeed the derivative is −1.

### The rules, without memorising them

You do not have to repeat the reasoning with $h$ every time. Let's do it once for $x^2$, with letters instead of numbers:

$$
\frac{(x + h)^2 - x^2}{h} = \frac{x^2 + 2xh + h^2 - x^2}{h} = \frac{2xh + h^2}{h} = 2x + h
$$

When $h$ becomes tiny, $2x$ remains. So the derivative of $x^2$ is $2x$, at any point: at $x = 3$ it is 6, as we found. All the others are worked out in a similar way. These are the ones you will meet all the time:

| Function | Derivative | Worth remembering |
|---|---|---|
| a fixed number, like $5$ | $0$ | something that does not change has zero slope |
| $a\,x$ | $a$ | the slope of a line is always the same |
| $x^n$ | $n\,x^{n-1}$ | the exponent comes down in front and drops by 1 |
| $e^x$ | $e^x$ | the exponential equals its own slope |
| $\ln(x)$ | $\frac{1}{x}$ | it grows more and more slowly |
| $\sigma(x)$, the sigmoid | $\sigma(x)\,(1 - \sigma(x))$ | computed from the result, with no extra exponentials |
| $\max(0, x)$, ReLU | $1$ if $x > 0$, otherwise $0$ | it lets everything through or nothing |

The $e^x$ row keeps the promise of the previous lesson. It is why $e$ is the favourite base: no other has such a simple derivative.

Two more rules let you combine functions. The derivative of a **sum** is the sum of the derivatives: if the total bill is food plus drinks, the total increase is the increase in food plus the increase in drinks. For a **product**, hold one factor still at a time:

$$
(f + g)' = f' + g' \qquad\qquad (f \cdot g)' = f' \cdot g + f \cdot g'
$$

Picture a rectangle of width $f$ and height $g$. Widen it slightly and the area grows by a strip of height $g$. Make it slightly taller and it grows by a strip of width $f$. The total increase is the sum of the two strips.

### Many inputs: partial derivatives

The shower has two taps, a model billions. When a function has several inputs you ask for the derivative **with respect to one at a time**, keeping all the others still. It is called a **partial derivative** and is written with a rounded "d", $\partial$.

Take a valley described by this formula, where $x$ and $y$ are the position and $f$ is the height:

$$
f(x, y) = x^2 + 3y^2
$$

For the derivative with respect to $x$, treat $y$ as any fixed number. The piece $3y^2$ does not change, so its derivative is zero, and $2x$ remains. For the one with respect to $y$, do the opposite:

$$
\frac{\partial f}{\partial x} = 2x \qquad\qquad \frac{\partial f}{\partial y} = 6y
$$

At the point $[2, 1]$ they are 4 and 6. It means that, from there, moving along $y$ changes the height one and a half times as fast as moving along $x$.

### The gradient: the arrow that points uphill

Put all the partial derivatives in a vector and you get the **gradient**. It is written $\nabla$, an upside-down triangle read "nabla":

$$
\nabla f = \left[\frac{\partial f}{\partial x},\ \frac{\partial f}{\partial y}\right] = [2x,\ 6y]
$$

At the point $[2, 1]$ the gradient is $[4, 6]$. It is a vector, so you can draw it as an arrow, and this arrow has a beautiful property: **it always points in the direction where you climb fastest**.

![Contour lines of a valley with the gradient at a few points](figures/gradient.en.svg)

*The valley seen from above. Each line joins points at the same height, as on a hiking map. The gradient is perpendicular to the lines and points uphill.*

Why exactly the steepest climb? Because if you take a tiny step $\mathbf{s}$, the height changes by about $\nabla f \cdot \mathbf{s}$: a dot product. From the first lesson you know that the dot product is largest when the two vectors point the same way, zero when they are perpendicular and negative when they are opposite. So:

- a step **along** the gradient climbs as much as possible;
- a **perpendicular** step leaves the height almost unchanged: you are walking along a contour line;
- a step in the **opposite** direction goes down as much as possible.

All of neural network training is in that last sentence. The height is the loss, the position is the set of weights. You compute the gradient, take a step the opposite way, and start again. It is called **gradient descent**:

$$
\mathbf{w}_{\text{new}} = \mathbf{w} - \eta\,\nabla \text{loss}(\mathbf{w})
$$

The Greek letter $\eta$ ("eta") is the **learning rate**, how long the step is. A whole lesson is devoted to it, coming up soon.

### The chain rule: following an effect along a chain

One problem remains. In a model a weight does not act on the loss directly: it changes a number, which goes into a function, which goes into another, and so on to the end. How do you compute the derivative at the end of the chain?

Start from an everyday example. You are paid by the hour: each extra hour earns you 15 euros. Each euro is worth 1.10 dollars. How many more dollars do you earn per extra hour? $15 \cdot 1.10 = 16.50$. You **multiplied** the two effects without thinking about it.

The chain rule says exactly this. If $y$ depends on $u$ and $u$ depends on $x$:

$$
\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}
$$

With functions: take $y = (3x + 1)^2$. Inside there is $u = 3x + 1$, outside there is $y = u^2$. The derivative of the outer piece is $2u$, that of the inner piece is 3, so:

$$
\frac{dy}{dx} = 2u \cdot 3 = 6\,(3x + 1)
$$

At $x = 1$ it is 24. Quick check: $4^2 = 16$ and $(3 \cdot 1.01 + 1)^2 = 4.03^2 = 16.2409$. The increase is 0.2409 for a move of 0.01, that is about 24.

If there are ten steps, you multiply ten derivatives. Each one is called a **local derivative**, because it concerns a single step and does not need to know what comes before or after. This is what makes the chain rule so powerful: **a huge calculation splits into many trivial pieces**.

### A neuron, from start to finish

Let's apply everything to a real case, the smallest possible. We want to predict whether a student will pass an exam from the hours of study $x$. The model is a neuron with a single input:

$$
z = w x + b \qquad y = \sigma(z) \qquad \text{loss} = (y - t)^2
$$

$w$ and $b$ are the weights to find. The sigmoid turns $z$ into a number between 0 and 1, the probability of passing. $t$ is the right answer (*target*): 1 if the exam was passed. The loss is the square of the error.

The student studied $x = 2$ hours and passed, so $t = 1$. We start with random weights, $w = 0.5$ and $b = -2$. First you compute the values going forward, one step at a time. This is the **forward** pass:

- $z = 0.5 \cdot 2 - 2 = -1$
- $y = \sigma(-1) = 0.269$
- $\text{loss} = (0.269 - 1)^2 = 0.534$

The model gives only a 27% chance, but the student passed: it is wrong. How should $w$ change? You start from the end and go back, one step at a time. This is the **backward** pass:

- how much does the loss change if $y$ changes? $2(y - t) = 2(0.269 - 1) = -1.462$
- how much does $y$ change if $z$ changes? $y(1 - y) = 0.269 \cdot 0.731 = 0.197$
- how much does $z$ change if $w$ changes? $x = 2$

The chain rule says to multiply them:

$$
\frac{\partial\,\text{loss}}{\partial w} = \frac{\partial\,\text{loss}}{\partial y} \cdot \frac{\partial y}{\partial z} \cdot \frac{\partial z}{\partial w} = -1.462 \cdot 0.197 \cdot 2 = -0.575
$$

![The neuron as a chain of steps, with values and derivatives](figures/chain.en.svg)

*Blue arrows carry the values forward, orange ones bring the derivatives back.*

The result is negative: increasing $w$ lowers the loss. That is what we expected, because the student passed and the model must give more importance to hours of study. For $b$ the only difference is the last step, where $\frac{\partial z}{\partial b} = 1$: you get $-0.287$.

Notice a detail: the first two factors are the same for $w$ and for $b$. You only need to compute them once. In a network with millions of weights this reuse saves an enormous amount of work, and it has a name, **backpropagation**. You will build it in a few lessons.

### When there is more than one path

One last case is missing. If a variable affects the result along several paths, the contributions **add up**. If you work one more hour you earn 15 euros, but you spend 4 on lunch: the total effect is $15 - 4 = 11$.

$$
\frac{dy}{dx} = \frac{\partial y}{\partial u}\frac{du}{dx} + \frac{\partial y}{\partial v}\frac{dv}{dx}
$$

For example, in $y = x \cdot x$ the variable appears twice. The first path contributes $x$, and so does the second: $2x$ in all, the derivative of $x^2$ we already know. The rule to remember is short: **multiply along a path, add across paths**.

## Build it

### Step 1: bringing the two points closer

We compute the slope of $x^2$ at 3, with smaller and smaller $h$.

```python
def f(x):
    return x ** 2

for h in (1, 0.1, 0.01, 0.0001):
    print(f"h = {h:<7} slope = {(f(3 + h) - f(3)) / h:.4f}")
```
```text
h = 1       slope = 7.0000
h = 0.1     slope = 6.1000
h = 0.01    slope = 6.0100
h = 0.0001  slope = 6.0001
```

The value approaches 6, as the rule $2x$ predicts.

### Step 2: measuring a derivative and comparing it with the rule

Instead of $x$ and $x + h$ we use two points on either side, $x - h$ and $x + h$. This is called a **central difference** and is much more accurate, because the errors on the right and on the left almost cancel. Each entry of the dictionary holds a function and the derivative given by the table of rules.

```python
def derivative(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)     # one step on each side of x

import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

rules = {
    "x**3":    (lambda x: x ** 3,  lambda x: 3 * x ** 2),
    "exp(x)":  (math.exp,          math.exp),
    "ln(x)":   (math.log,          lambda x: 1 / x),
    "sigmoid": (sigmoid,           lambda x: sigmoid(x) * (1 - sigmoid(x))),
}
for name, (function, rule) in rules.items():
    print(f"{name:8s} measured {derivative(function, 2):.6f}   rule {rule(2):.6f}")
```
```text
x**3     measured 12.000000   rule 12.000000
exp(x)   measured 7.389056   rule 7.389056
ln(x)    measured 0.500000   rule 0.500000
sigmoid  measured 0.104994   rule 0.104994
```

The two columns agree. Keep this trick, because it is the best way to find out whether a derivative worked out by hand is wrong.

### Step 3: the gradient

With several inputs you repeat the same measurement moving one at a time. `step` is a vector of zeros with a single non-zero value: that of the input we are moving.

```python
import numpy as np

def numerical_gradient(f, x, h=1e-5):
    grad = np.zeros_like(x)
    for i in range(len(x)):
        step = np.zeros_like(x)
        step[i] = h                            # move one input, keep the others still
        grad[i] = (f(x + step) - f(x - step)) / (2 * h)
    return grad

def hill(p):
    return p[0] ** 2 + 3 * p[1] ** 2

p = np.array([2.0, 1.0])
print("gradient", numerical_gradient(hill, p).round(4), "  by hand", np.array([2 * p[0], 6 * p[1]]))
```
```text
gradient [4. 6.]   by hand [4. 6.]
```

### Step 4: checking the uphill direction

We start from $[2, 1]$, where the height is 7, and take a step of length 0.01 in five different directions, turning the gradient by 45 degrees each time. You will recognise the rotation matrix from the lesson on linear algebra.

```python
g = numerical_gradient(hill, p)
g = g / np.linalg.norm(g)
print("height now", hill(p))
for degrees in (0, 45, 90, 135, 180):
    a = np.radians(degrees)
    rotate = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    change = hill(p + 0.01 * rotate @ g) - hill(p)
    print(f"step at {degrees:3d} degrees from the gradient: change {change:+.4f}")
```
```text
height now 7.0
step at   0 degrees from the gradient: change +0.0723
step at  45 degrees from the gradient: change +0.0513
step at  90 degrees from the gradient: change +0.0002
step at 135 degrees from the gradient: change -0.0509
step at 180 degrees from the gradient: change -0.0719
```

The steepest climb is at 0 degrees, that is along the gradient. At 90 degrees the height hardly changes. At 180 you go down as much as possible. That is what the dot product predicted.

### Step 5: forward and backward through a neuron

Here is the student neuron, with the same numbers we worked out by hand. First the forward pass, then the local derivatives, then the products. In the last line we check the result against the measured gradient.

```python
x, target = 2.0, 1.0                           # hours of study, result: passed
w, b = 0.5, -2.0                               # the weights to improve

z = w * x + b                                  # forward: one step at a time
y = sigmoid(z)
loss = (y - target) ** 2
print(f"z = {z:.3f}  y = {y:.3f}  loss = {loss:.3f}")

dloss_dy = 2 * (y - target)                    # local derivatives
dy_dz = y * (1 - y)
dz_dw, dz_db = x, 1.0
dw = dloss_dy * dy_dz * dz_dw                  # chain rule: multiply along the path
db = dloss_dy * dy_dz * dz_db
print(f"dloss/dw = {dw:.4f}  dloss/db = {db:.4f}")

def loss_of(p):
    return (sigmoid(p[0] * x + p[1]) - target) ** 2

print("measured", numerical_gradient(loss_of, np.array([w, b])).round(4))
```
```text
z = -1.000  y = 0.269  loss = 0.534
dloss/dw = -0.5749  dloss/db = -0.2875
measured [-0.5749 -0.2875]
```

### Step 6: learning

We repeat the calculation 200 times, and each time move $w$ and $b$ in the direction opposite to the derivative. The learning rate here is 1.

```python
for step in range(1, 201):
    y = sigmoid(w * x + b)
    slope = 2 * (y - target) * y * (1 - y)
    w -= 1.0 * slope * x                       # against the gradient: downhill
    b -= 1.0 * slope
    if step in (1, 10, 200):
        print(f"step {step:3d}: w = {w:.2f}  b = {b:.2f}  loss = {loss_of([w, b]):.4f}")
```
```text
step   1: w = 1.07  b = -1.71  loss = 0.1540
step  10: w = 1.89  b = -1.31  loss = 0.0061
step 200: w = 2.54  b = -0.98  loss = 0.0003
```

After a single step the loss goes from 0.534 to 0.154. After 200 it is almost zero: the neuron has learned that this student passed.

![The loss goes down at every step](figures/descent.en.svg)

*It drops fast at first, then more and more slowly: near the minimum the slope is small, so the steps are too.*

Of course, learning a single example is not much use. But the procedure is identical to the one used for the largest models in the world: forward, loss, backward, a step downhill.

Run it: `python learn.py run 8`.

## In production

### Why measuring is not enough

The method of step 3 always works, but for each weight you have to compute the function twice. With a billion weights you need two billion forward passes to take **a single step**. Backpropagation gets the same gradient for the cost of a few forward passes, however many weights there are. It is the difference between an impossible calculation and one that takes a fraction of a second.

| | Measuring each derivative | Chain rule backwards |
|---|---|---|
| Forward passes needed with $n$ weights | $2n$ | about 2 or 3 |
| Accuracy | approximate | exact, apart from rounding |
| When to use it | for checking | for training |

### The gradient check

Measuring is still precious as a check. Every time you write a derivative by hand, compare it with the central difference on a small example. In PyTorch, `torch.autograd.gradcheck` does it. To compare two gradients, look at the relative error:

$$
\frac{\lVert \mathbf{g}_{\text{computed}} - \mathbf{g}_{\text{measured}} \rVert}{\lVert \mathbf{g}_{\text{computed}} \rVert + \lVert \mathbf{g}_{\text{measured}} \rVert}
$$

Below $10^{-6}$ all is well. Above $10^{-3}$ there is almost certainly a mistake.

### Why gradients vanish, or explode

The chain rule multiplies one local derivative per layer. The derivative of the sigmoid is at most 0.25. With 20 layers in a row, the gradient reaching the first one is multiplied by at most $0.25^{20} \approx 10^{-12}$: practically zero, and the first layers do not learn. This is the **vanishing gradient**. If the local derivatives are larger than 1 the opposite happens, the **exploding gradient**.

Many choices you will meet in modern networks are there to keep that product close to 1: ReLU, whose derivative is 1 for all positive numbers, weight initialisation, normalisation, connections that skip layers.

## Where it breaks

**You add the gradient instead of subtracting it.** The loss goes up at every step. The gradient points uphill: to go down you need the minus sign.

**You use an $h$ that is too small.** It seems that smaller must be better, but it is not. With $h = 10^{-15}$ the two values of $f$ are almost identical, their difference loses nearly all its significant digits and the result becomes random. For the central difference a value around $10^{-5}$ is almost always fine.

**You forget a piece of the chain.** The derivative of $(3x + 1)^2$ is not $2(3x + 1)$: the 3 that comes from the inside is missing. It is the most common mistake with the chain rule, and the gradient check finds it at once.

**You use values that were already updated.** If you change $w$ and then compute the derivative of $b$ with the new $w$, you are mixing two different moments. First compute all the derivatives, then update all the weights.

**You think a zero derivative means "minimum found".** It can also be a maximum, or a saddle point: flat, but with a climb on one side and a descent on the other, like a mountain pass.

**You look for a derivative where there is none.** ReLU has a corner at 0: on the left the slope is 0, on the right it is 1. Libraries pick 0 by convention, and in practice it is not a problem. A step, however, is flat everywhere: its derivative is zero and the model gets no direction at all. That is why accuracy, which changes in jumps, cannot be used as a loss.

## Key terms

| Term | What it means |
|---|---|
| Derivative | The slope of a function at a point: how much the output changes if the input changes by a tiny amount |
| Tangent line | The line that touches the curve at a point and has the same slope |
| Limit | The value you get closer and closer to, even without ever reaching it |
| Partial derivative | The derivative with respect to a single input, keeping the others still |
| Gradient | The vector of all partial derivatives: it points to the steepest climb |
| Contour line | A line joining the points where the function has the same value |
| Loss | The number that measures how wrong a model is |
| Gradient descent | Repeating small steps in the direction opposite to the gradient |
| Learning rate | How long each step is |
| Chain rule | Along a chain of functions derivatives multiply; across different paths they add up |
| Local derivative | The derivative of a single step in the chain |
| Forward | Computing the values, from the input to the loss |
| Backward | Computing the derivatives, from the loss back to the input |
| Gradient check | Comparing a computed gradient with a measured one |

## Exercise: The gradients of a neuron, computed and checked

In the lesson you followed the chain rule by hand for a neuron with a single input and a single student. Here there are many inputs and many examples: each row of `X` is an example, each column an input.

First write `numerical_gradient`, which measures the gradient by moving one number at a time. Then write `neuron_gradients`, which computes it with the chain rule. Finally `relative_error`, which compares the two results in a way that works with both large and tiny numbers. When the first two agree, you know your derivatives are right.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 8
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Derivatives by hand.** Find the derivative of $x^3$, of $5x^2 + 2x$ and of $e^{2x}$. *Hint: the last one needs the chain rule, and what sits inside is $2x$.*
2. **Find the minimum.** For which $x$ is $f(x) = x^2 - 6x + 10$ lowest? Solve it with the derivative, then check with gradient descent starting from $x = 0$. *Hint: at the minimum the derivative is zero.*
3. **Which $h$ to choose?** Measure the derivative of $x^3$ at 2 with $h = 10^{-1}, 10^{-3}, \dots, 10^{-15}$ and plot the error on a logarithmic scale. What shape does it have? *Hint: the right value is 12; use `plt.loglog`.*
4. **Two students.** Add a second student who studied 0.5 hours and did not pass ($t = 0$). The loss is the average of the two. Which $w$ and $b$ does the neuron find? *Hint: the derivative of an average is the average of the derivatives.*

**Done when** the gradient you worked out by hand and the measured one agree with two students as well, and you can explain in your own words why the loss goes down more and more slowly.

## Check your understanding

**1. The derivative of a function at a point is −4. What does it mean?**

- **A.** The function is worth −4 at that point
- **B.** If the input goes up by a tiny amount, the output goes down by about 4 times as much
- **C.** The function has a minimum there

<details>
<summary>Answer</summary>

**B.** The derivative is a slope, not a value. The minus sign says the function is going down.

</details>

**2. What is the derivative at the lowest point of a valley?**

- **A.** The smallest possible value
- **B.** It depends on how deep the valley is
- **C.** Zero

<details>
<summary>Answer</summary>

**C.** At the bottom the ground is flat: it goes down on the left, up on the right, and in between the slope is zero.

</details>

**3. Which way does the gradient point?**

- **A.** Towards the steepest climb
- **B.** Towards the minimum
- **C.** Always towards the origin

<details>
<summary>Answer</summary>

**A.** That is why training moves the opposite way: you subtract the gradient, you do not add it.

</details>

**4. y depends on u with derivative 3, and u depends on x with derivative 2. What is the derivative of y with respect to x?**

- **A.** 5
- **B.** 6
- **C.** 1.5

<details>
<summary>Answer</summary>

**B.** It is the chain rule: effects along the chain multiply. If x goes up by 1, u goes up by 2, and y by 3 for each of those 2.

</details>

**5. The sigmoid receives 10 as input. Why does the gradient passing through it almost vanish?**

- **A.** Because the curve is almost flat there, so its derivative is close to zero
- **B.** Because 10 is too large a number for the computer
- **C.** Because the sigmoid has no derivative

<details>
<summary>Answer</summary>

**A.** The chain rule multiplies by the local derivative. If it is almost zero, everything before it receives a tiny signal.

</details>

## Go deeper

- [3Blue1Brown: Essence of calculus](https://www.3blue1brown.com/topics/calculus)
- [Khan Academy: The gradient](https://www.khanacademy.org/math/multivariable-calculus/multivariable-derivatives/partial-derivative-and-gradient-articles/a/the-gradient)
- [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/)

---

[← 7. Functions, exponentials and logarithms](../07-functions-exp-log/README.md) &nbsp;·&nbsp; [9. Probability: reasoning under uncertainty →](../09-probability-for-ml/README.md)
