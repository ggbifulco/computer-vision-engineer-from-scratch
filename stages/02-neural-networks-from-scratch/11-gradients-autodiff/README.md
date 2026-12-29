[Computer Vision Engineer from scratch](../../../README.md) / [Neural networks from scratch](../README.md)

# Backpropagation and autograd from scratch

Build in a hundred lines the engine that computes gradients on its own, the same one that sits inside PyTorch, and use it to train your first small network.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/11-gradients-autodiff/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/gradients-autodiff)

## Why you need it

In the lesson on derivatives you corrected by hand the weights of a neuron with a single input. Three steps, three local derivatives, one multiplication. It took you a few minutes.

A small language model has seven billion weights. Every training step needs the derivative of the loss with respect to **each** of them, and there are hundreds of thousands of steps. By hand it is impossible. But even a computer could not do it with the most obvious method: trying to move one weight at a time means running the model seven billion times. At one second per run, that is more than **two hundred years for a single step**.

And yet models do get trained. The credit goes to an algorithm that computes all the gradients together, in a time comparable to two or three runs of the model. It is called **backpropagation**.

The idea is simple, and you already know it: it is the chain rule, applied from the end towards the beginning. The surprising part is another one. A program can **remember by itself** which operations it performed and then walk through them backwards, without anyone writing a single formula. That is what PyTorch does when you write `loss.backward()`, and the mechanism is called **autograd**, from *automatic gradient*.

In this lesson you build it. At the end you will have:

- a class `Value` that behaves like a number but remembers where it comes from;
- a function `backward` that computes all the gradients;
- a small neural network, trained with your engine, that solves a problem no single neuron can.

You need the lesson on derivatives and the chain rule. If you do not remember the sentence "along a path you multiply, across paths you add", read that part again: here it becomes code.

## How it works

### Breaking a calculation into a graph

Take any calculation:

$$
\text{loss} = (x \cdot y + z)^2
$$

To run it, the computer performs one operation at a time. First $q = x \cdot y$, then $s = q + z$, finally $\text{loss} = s^2$. We can draw each value as a box and each operation as a circle connecting them. The drawing is called a **computational graph**.

![The graph of the calculation, with values and gradients](figures/graph.en.svg)

*In each box the blue number is the value, the orange one the gradient. Values are computed left to right, gradients right to left.*

Any model, even the largest, is a graph like this: a huge number of nodes, but made of a few simple operations. Sums, products, exponentials, maximums. If you know what to do with each of these, you know what to do with the whole model.

### Forward: computing the values

The **forward** pass is the ordinary calculation. With $x = 2$, $y = -3$ and $z = 4$ you get $q = -6$, $s = -2$, $\text{loss} = 4$. The only extra is that **we keep all the intermediate values**. We will need them in a moment.

### Backward: computing the gradients

The **backward** pass answers one question for each box: *if this value goes up by a tiny amount, how much does the loss change?* The number that answers is its gradient. Start from the end, where the answer is easy: if the loss goes up by a tiny amount, the loss goes up by that same amount. So the gradient of the loss is **1**.

Then go back. At each operation apply the chain rule: the gradient coming from the right, times the local derivative.

- **The square.** The derivative of $s^2$ is $2s = -4$. So the gradient of $s$ is $-4 \cdot 1 = -4$.
- **The sum.** In $s = q + z$, if $q$ goes up by 1, $s$ also goes up by 1. The local derivative is 1, for both $q$ and $z$. They both receive $-4$.
- **The product.** In $q = x \cdot y$, if $x$ goes up by 1, $q$ goes up by $y$. The gradient of $x$ is $y \cdot (-4) = 12$, that of $y$ is $x \cdot (-4) = -8$.

The gradient of $x$ is 12. Let's check by moving $x$ from 2 to 2.01: $(2.01 \cdot (-3) + 4)^2 = (-2.03)^2 = 4.1209$. The loss went up by 0.1209, about 12 times 0.01. It works.

### Each operation only knows about itself

Look at what happened: to compute the gradients, no operation needed to see the whole graph. The product knows only two things: the values of its inputs, and the gradient reaching it from the right. A few local rules are enough:

![The rules for sum, product and branching](figures/rules.en.svg)

*A sum passes the same gradient to everyone. A product swaps the values. When a value takes two paths, the gradients coming back add up.*

The full table for the operations we will use, where $g$ is the gradient reaching the output:

| Operation | What it passes back |
|---|---|
| $c = a + b$ | $g$ to $a$, $g$ to $b$ |
| $c = a \cdot b$ | $b \cdot g$ to $a$, $a \cdot g$ to $b$ |
| $c = \tanh(a)$ | $(1 - c^2) \cdot g$ to $a$ |

$\tanh$, "hyperbolic tangent", is a cousin of the sigmoid: the same S shape, but with outputs between −1 and 1 instead of 0 and 1. Its derivative is handy because it is computed from the result.

Now you can see why the intermediate values had to be kept: to pass the gradient back, the product must remember $a$ and $b$. It is also why **training a model takes much more memory than using it**: during training all intermediate values stay in memory until the backward pass.

### When a value is used more than once

In a network it happens all the time: the output of a neuron enters every neuron of the next layer. In that case the value affects the loss through several paths, and the contributions **add up**:

$$
\frac{\partial\,\text{loss}}{\partial a} = \sum_{\text{paths}} \frac{\partial\,\text{loss}}{\partial c_i} \cdot \frac{\partial c_i}{\partial a}
$$

In code it becomes a tiny detail, `+=` instead of `=`. Forgetting it is the most classic mistake of anyone writing an autograd.

### In which order to go back

There is one last difficulty. A node can pass its gradient back only once it has received **all** of it, from every path. If it starts too early, it hands out an incomplete value.

We need an order in which each node comes after all the ones it depends on. It is called a **topological sort**, a complicated name for an everyday idea: socks first, then shoes. Once you have the forward order, for the backward pass you just walk it in reverse.

To find it, use a small recursive function: to put a node on the list, first put on the list the ones it was computed from, then add the node itself.

### Why it pays to start from the end

You could also apply the chain rule forwards, starting from the inputs. The result would be the same, but not the cost.

Starting from an input, you find out how **that** weight affects everything else. For another weight you have to start over. Starting from the end, you find out how **all** the values affect the loss, in a single pass. In training we have billions of inputs (the weights) and a single output (the loss), so it pays to start from the output.

![The cost of the two methods as the number of weights grows](figures/cost.en.svg)

*Moving one weight at a time, the cost grows with the number of weights. With backpropagation it stays at about three runs, whatever the size.*

The slow method is still useful, though. It is used on small networks, to check that the fast one contains no mistakes. It is called a **gradient check** and you already used it in the lesson on derivatives.

### From the graph to a neural network

A neuron is a combination of operations we know. It multiplies each input by a weight, adds everything up, adds a number called the **bias** and applies a function, here $\tanh$:

$$
y = \tanh(w_1 x_1 + w_2 x_2 + b)
$$

![A neuron split into elementary operations](figures/neuron.en.svg)

*Sums, products and a tanh: if our engine can do these three things, it can train a neuron.*

A network is a set of neurons where the outputs of some are the inputs of others. The graph grows, the rules do not. We will build a network with two inputs, four neurons in the middle and one at the end, and make it learn this task: **answer +1 if the two numbers have different signs, −1 if they have the same sign**.

It looks trivial, but it is a famous problem, known as **XOR**. A single neuron cannot solve it: it splits the plane with a line, and no line separates the two pairs of opposite corners. With a few more neurons, though, it can be done.

## Build it

### Step 1: forward and backward by hand

Before automating, let's write in code the calculation of the figure. Each line of the backward pass matches a line of the forward pass, read in reverse.

```python
x, y, z = 2.0, -3.0, 4.0

q = x * y                                    # forward: -6
s = q + z                                    # -2
loss = s ** 2                                # 4

dloss = 1.0                                  # backward: start from the end
ds = 2 * s * dloss
dq, dz = 1.0 * ds, 1.0 * ds                  # a sum passes the gradient on, unchanged
dx, dy = y * dq, x * dq                      # a product swaps the two values
print("loss", loss, "  dx", dx, " dy", dy, " dz", dz)
```
```text
loss 4.0   dx 12.0  dy -8.0  dz -4.0
```

These are the numbers in the graph. It works, but if you change the formula you have to rewrite everything. We want the program to derive the second part from the first.

### Step 2: a number that remembers where it comes from

The class `Value` holds a number and four extra pieces of information: the gradient (`grad`, zero at first), the values it was computed from (`parents`), the name of the operation and a function, `push_back`, that knows how to pass the gradient back.

In Python you can decide what happens when someone writes `a + b` between two objects: just define the special method `__add__`. For products there is `__mul__`. Each time an operation runs we create a new `Value` and attach the function for the way back. The graph **builds itself** while the calculation goes on.

```python
class Value:
    def __init__(self, data, parents=(), op=""):
        self.data = float(data)
        self.grad = 0.0
        self.parents = parents               # the values it was computed from
        self.op = op
        self.push_back = lambda: None        # how to pass the gradient to the parents

    def __repr__(self):
        return f"Value({self.data:.3f}, grad={self.grad:.3f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def push_back():
            self.grad += out.grad
            other.grad += out.grad
        out.push_back = push_back
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def push_back():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out.push_back = push_back
        return out

    __radd__, __rmul__ = __add__, __mul__    # so that 3 + v and 3 * v work too

x, y, z = Value(2), Value(-3), Value(4)
s = x * y + z
loss = s * s
print(loss, " made with", loss.op, " from", loss.parents)
```
```text
Value(4.000, grad=0.000)  made with *  from (Value(-2.000, grad=0.000), Value(-2.000, grad=0.000))
```

The loss is 4 and knows it came from a product between $s$ and $s$. The `push_back` functions already exist, but nobody has called them yet: all the gradients are zero.

Notice the `+=`. In `s * s` the same value is both `self` and `other`, so it receives two contributions.

### Step 3: the automatic backward pass

`sort_graph` produces the order: `visit` adds a node to the list only after all its `parents`. `backward` sets the gradient of the last node to 1, walks the list in reverse and calls `push_back` on each. It is four lines, and it is the heart of every deep learning library.

```python
def sort_graph(last):
    order, seen = [], set()
    def visit(v):
        if v not in seen:
            seen.add(v)
            for parent in v.parents: visit(parent)
            order.append(v)                  # added only after everything it depends on
    visit(last)
    return order

def backward(last):
    last.grad = 1.0
    for v in reversed(sort_graph(last)):
        v.push_back()

backward(loss)
print("values, in order:", [v.data for v in sort_graph(loss)])
print("dx", x.grad, " dy", y.grad, " dz", z.grad)
```
```text
values, in order: [2.0, -3.0, -6.0, 4.0, -2.0, 4.0]
dx 12.0  dy -8.0  dz -4.0
```

The same gradients as in step 1, but this time **we wrote no derivative** for this formula. Change it as you like, as long as you use sums and products, and it will keep working.

### Step 4: adding tanh and checking

We add a new operation: just say how it is computed and how it passes the gradient back. Then we run a gradient check on an expression where `a` appears three times, the case where mistakes are easiest.

```python
import math

def tanh(v):
    t = math.tanh(v.data)
    out = Value(t, (v,), "tanh")
    def push_back():
        v.grad += (1 - t * t) * out.grad
    out.push_back = push_back
    return out

def expression(a, b):
    return tanh(a * b + a) * a               # a is used three times

a, b = Value(0.5), Value(-0.3)
backward(expression(a, b))

h = 1e-6
up = expression(Value(0.5 + h), Value(-0.3)).data
down = expression(Value(0.5 - h), Value(-0.3)).data
print(f"autograd {a.grad:.8f}   measured {(up - down) / (2 * h):.8f}")
```
```text
autograd 0.64677357   measured 0.64677357
```

Eight identical decimals. Try changing a `+=` into `=` and run it again: you will see the two numbers part ways.

### Step 5: neurons and a network

A `Neuron` creates a random weight for each input, and a bias. The special method `__call__` lets you use an object as if it were a function: `net(x)`. The `Network` has a hidden layer (*hidden* because it sits between input and output) and a final neuron. `parameters()` collects all the weights, so we can update them.

```python
import random
random.seed(1)

class Neuron:
    def __init__(self, inputs):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(inputs)]
        self.b = Value(0)
    def __call__(self, x):
        return tanh(sum((w * xi for w, xi in zip(self.w, x)), self.b))
    def parameters(self):
        return self.w + [self.b]

class Network:
    def __init__(self, inputs, hidden):
        self.hidden = [Neuron(inputs) for _ in range(hidden)]
        self.output = Neuron(hidden)
    def __call__(self, x):
        return self.output([neuron(x) for neuron in self.hidden])
    def parameters(self):
        return [p for n in self.hidden + [self.output] for p in n.parameters()]

net = Network(inputs=2, hidden=4)
print("weights to train:", len(net.parameters()))
```
```text
weights to train: 17
```

Seventeen weights: each of the 4 hidden neurons has 2 weights and a bias (12 in all), the final one has 4 weights and a bias.

### Step 6: training

Here is the loop you will find in every training program, from the smallest to the largest:

1. **forward**: compute the answers and the loss, here the average of the squared errors;
2. **reset** the gradients from the previous step;
3. **backward**: compute the new ones;
4. **update**: move each weight by a small step against its gradient.

```python
points = [([-1, -1], -1), ([-1, 1], 1), ([1, -1], 1), ([1, 1], -1)]   # 1 if the two signs differ

history = []
for step in range(201):
    loss = Value(0)
    for x, target in points:
        error = net(x) + (-target)
        loss = loss + error * error * 0.25
    for p in net.parameters(): p.grad = 0.0        # forget the previous step
    backward(loss)
    for p in net.parameters(): p.data -= 0.2 * p.grad
    history.append(loss.data)
    if step in (0, 20, 50, 200): print(f"step {step:3d}  loss {loss.data:.4f}")

print("answers:", [round(net(x).data, 2) for x, _ in points], " wanted:", [t for _, t in points])
print("nodes in the graph of one loss:", len(sort_graph(loss)))
```
```text
step   0  loss 1.0195
step  20  loss 0.1236
step  50  loss 0.0321
step 200  loss 0.0053
answers: [-0.93, 0.92, 0.92, -0.94]  wanted: [-1, 1, 1, -1]
nodes in the graph of one loss: 190
```

The loss goes from 1.02 down to 0.005, and the answers are very close to the ones we want. The graph of a single loss has 190 nodes, and your engine walks through them all without you having to think about it.

![The network's answers over the whole plane, and the loss curve](figures/xor.en.svg)

*On the left, the network's answer for each pair of numbers: blue towards +1, orange towards −1. It learned to draw a band, which no single neuron could produce.*

Pause on this result for a moment. Nobody told the network to draw a band. We gave it four examples and a way to correct itself, and the shape came out on its own.

Run it: `python learn.py run 11`.

## In production

### The same calculation in PyTorch

Compare it with your code. `requires_grad=True` says to remember the operations, that is to build the graph:

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(-3.0, requires_grad=True)
z = torch.tensor(4.0, requires_grad=True)

loss = (x * y + z) ** 2
loss.backward()
print(x.grad, y.grad, z.grad)     # tensor(12.) tensor(-8.) tensor(-4.)
```

The biggest difference is that PyTorch works on whole matrices. The nodes of its graph are not single numbers but tables with millions of values, and each operation runs in parallel on the graphics card. Your engine does the same sums, thousands of times more slowly.

### When you do not need the graph, turn it off

If you are only using a model that is already trained, building the graph wastes memory and time. Put the code inside `with torch.no_grad():` or `torch.inference_mode():`, and PyTorch stops recording.

### When memory is not enough

Intermediate values often take more space than the weights themselves. With **gradient checkpointing** only some are saved, and the others are recomputed during the backward pass: less memory, in exchange for slower training.

### Sometimes it pays not to reset

The fact that gradients accumulate can be useful. If only 8 examples at a time fit in the graphics card's memory but you would like 32, you can run forward and backward four times without resetting, and update the weights once. It is called **gradient accumulation**. Remember to divide the loss by 4, otherwise the step becomes four times as long.

## Where it breaks

**You forget to reset the gradients.** The first step is fine, then the loss swings or explodes. In PyTorch the missing line is `optimizer.zero_grad()`.

**You write `=` instead of `+=`.** With simple formulas everything works. As soon as a value is used twice, the gradient is wrong and you get no error. Only a gradient check finds it.

**You leave the graph without noticing.** In PyTorch, if you turn a tensor into NumPy or take its value with `.item()`, you get an ordinary number that remembers nothing. If you then use it in the loss, the weights before it receive no gradient. The symptom is `grad` equal to `None`.

**You run the gradient check with the wrong shift.** If $h$ is too large the measurement is rough, if it is too small rounding errors win. With 64-bit numbers, $10^{-5}$ or $10^{-6}$ are fine. With 32-bit numbers the check is unreliable.

**You initialise all the weights to zero.** The neurons in a layer start equal, receive the same gradient and stay equal forever: it is like having just one. Initial values must be random.

**You confuse backward with updating.** `loss.backward()` computes the gradients but does not touch the weights. If the loss stays identical at every step, perhaps the line that moves them is missing.

## Key terms

| Term | What it means |
|---|---|
| Computational graph | The drawing of a calculation: values connected by operations |
| Forward pass | The ordinary calculation, from the inputs to the loss |
| Backward pass | The way back, which computes the gradients |
| Backpropagation | The chain rule applied from the end to the beginning, reusing results |
| Autograd | A system that records operations and computes gradients on its own |
| Local derivative | The derivative of a single operation with respect to its inputs |
| Topological sort | An order in which each node comes after the ones it depends on |
| Gradient check | Comparing the computed gradient with a measured one |
| Tanh | An S-shaped function with outputs between −1 and 1 |
| Bias | The number a neuron adds to its weighted sum |
| Hidden layer | Neurons that sit between the input and the output |
| XOR | Answering "yes" only when two inputs differ |

## Exercise: Teaching your autograd new operations

The engine below is the one from the lesson, and it knows only sums and products. You add the exponential, the logarithm and powers with a fixed exponent, such as `x ** 3`. For each one you must say two things: how the result is computed, and how the gradient is passed back. You will find the local derivative in the table of the lesson on derivatives.

With these three pieces you can build the sigmoid without writing any new derivative: the graph takes care of it. The tests run a gradient check on each operation, and also check the case where the same value is used more than once.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 11
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Pen and paper.** Draw the graph of $f = (a + b) \cdot (b + 1)$ with $a = 2$ and $b = 3$, and compute the gradients of $a$ and $b$. Then check with `Value`. *Hint: $b$ takes two paths.*
2. **A new operation.** Add ReLU: if the value is positive it passes the gradient, otherwise it passes zero. Check it with a gradient check at a positive point and at a negative one. *Hint: copy the structure of `tanh`.*
3. **How many neurons do you need?** Retrain the XOR network with 1, 2, 3 and 8 hidden neurons, and with five different seeds for each. How often does it learn? *Hint: count a final loss below 0.05 as "learned".*
4. **Break it on purpose.** Remove the line that resets the gradients and plot the two loss curves, with and without. Describe what you see in two sentences.

**Done when** you can compute by hand the gradients of a graph with five nodes, and your ReLU passes the gradient check.

## Check your understanding

**1. What does backpropagation do?**

- **A.** It updates the model's weights
- **B.** It computes the gradient of the loss with respect to all weights, starting from the end
- **C.** It tries moving one weight at a time and sees what happens

<details>
<summary>Answer</summary>

**B.** It only computes gradients. Moving the weights is the job of gradient descent, which is a separate step.

</details>

**2. In c = a · b, with a = 5 and b = 3, the gradient of c is 2. What is the gradient of a?**

- **A.** 10
- **B.** 2
- **C.** 6

<details>
<summary>Answer</summary>

**C.** In a product each factor receives the gradient multiplied by the value of the other: 2 · 3 = 6.

</details>

**3. Why does the code say grad += and not grad =?**

- **A.** Because a value used several times gets a contribution from each path, and contributions add up
- **B.** Because it is faster
- **C.** Because gradients are always positive

<details>
<summary>Answer</summary>

**A.** With a plain = the last contribution would erase the earlier ones. With a · a, for example, you would get half of the right gradient.

</details>

**4. Why must the graph be walked in reverse order, and not in any order?**

- **A.** To save memory
- **B.** Because a node can pass its gradient back only once it has received all of it
- **C.** Because Python requires it

<details>
<summary>Answer</summary>

**B.** If a node started before receiving every contribution, it would pass back an incomplete value.

</details>

**5. Training does not work, and you find out you never reset the gradients between steps. What was happening?**

- **A.** Each step used the sum of all gradients computed so far
- **B.** The weights never changed
- **C.** The loss was computed twice

<details>
<summary>Answer</summary>

**A.** Gradients accumulate. The same holds in PyTorch: that is why every training loop has optimizer.zero_grad().

</details>

## Go deeper

- [Andrej Karpathy: micrograd](https://github.com/karpathy/micrograd)
- [3Blue1Brown: Backpropagation](https://www.3blue1brown.com/lessons/backpropagation)
- [PyTorch: A gentle introduction to torch.autograd](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html)

---

[← 10. Entropy and cross-entropy: measuring surprise](../10-entropy-cross-entropy/README.md) &nbsp;·&nbsp; [12. Optimisation: from gradient descent to Adam →](../12-optimization/README.md)
