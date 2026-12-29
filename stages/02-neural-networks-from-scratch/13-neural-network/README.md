[Computer Vision Engineer from scratch](../../../README.md) / [Neural networks from scratch](../README.md)

# Your first complete neural network

Put the whole module together: matrices, softmax, cross-entropy, backpropagation and mini-batches. With NumPy alone you build a network that separates three intertwined spirals.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 180 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/13-neural-network/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/neural-network)

## Why you need it

You have all the pieces on the table. You can multiply matrices, turn scores into probabilities, measure how wrong they are, compute gradients and use them to take a step. In this lesson you **put them together**.

Here is the problem. There are three groups of points, laid out on three spirals that wrap around each other. Given a new point, which spiral does it belong to? For a person looking at the drawing it is easy. For the classifier of the first lesson it is impossible: it splits the plane with straight lines, and no line follows a spiral. In fact it stops at 55% right answers.

The network you will write gets **99.8%** right, on points it has never seen. It is about eighty lines, NumPy only, with no deep learning library. It is also a real network, not a toy that merely resembles one. The same layers, the same loss and the same training loop are found inside language models, where it is mostly the sizes that change.

In this lesson you will see:

- why you need a non-linear function between one layer and the next, and what happens without it;
- how to follow numbers through a network, and how to bring gradients back with matrices;
- how to choose the initial weights, and why the wrong ones prevent learning;
- how to recognise a model that is learning by heart instead of understanding.

You need all the lessons of the module. If a step does not make sense, this is the right time to reread the one that explains it.

## How it works

### A neuron, a layer, a network

A **neuron** receives numbers, multiplies each by a weight, adds them up, adds a bias and applies a function. It is a dot product plus a final step:

$$
h = f(\mathbf{x} \cdot \mathbf{w} + b)
$$

A **layer** is a group of neurons looking at the same inputs, each with its own weights. Put the weights of each neuron in a column and you get a matrix $W$, and the whole layer becomes a single matrix product:

$$
\mathbf{h} = f(\mathbf{x}\,W + \mathbf{b})
$$

A **network** is a row of layers, where the output of one is the input of the next:

![A network with two inputs, three hidden neurons and two outputs](figures/network.en.svg)

*Each line is a weight. The numbers are those of the example below: the third hidden neuron is off.*

The layers in the middle are called **hidden**, because their values are neither data nor answers. A network built like this, with every neuron of a layer connected to every neuron of the next, is called an **MLP**, *multi-layer perceptron*.

### Following the numbers

Let's send the example $\mathbf{x} = [1, 2]$ through the network of the figure, with these weights:

$$
W_1 = \begin{bmatrix} 1 & -1 & 0.5 \\ 0.5 & 1 & -1 \end{bmatrix} \qquad \mathbf{b}_1 = [0,\ -0.5,\ 1] \qquad W_2 = \begin{bmatrix} 1 & -1 \\ 0.5 & 1 \\ -1 & 2 \end{bmatrix}
$$

**First layer.** Each neuron computes its own weighted sum:

- $1 \cdot 1 + 2 \cdot 0.5 + 0 = 2$
- $1 \cdot (-1) + 2 \cdot 1 - 0.5 = 0.5$
- $1 \cdot 0.5 + 2 \cdot (-1) + 1 = -0.5$

**Activation.** The function $f$ is called the **activation function**. The most common is **ReLU**, which lets positive values through and sets negative ones to zero: $\max(0, z)$. You get $[2,\ 0.5,\ 0]$. The third neuron is off, and for this example it does not count.

**Second layer.** $2 \cdot 1 + 0.5 \cdot 0.5 = 2.25$ and $2 \cdot (-1) + 0.5 \cdot 1 = -1.5$. These are the **logits**, the scores of the two classes. No ReLU here: a score may be negative.

**Softmax.** The logits become probabilities: 97.7% and 2.3%. The network is fairly sure it is the first class.

### Why the activation function is needed

What happens if you remove ReLU? Two layers become $\mathbf{x}\,W_1\,W_2$. But $W_1 W_2$ is a product of matrices, and the result is a single matrix:

$$
(\mathbf{x}\,W_1)\,W_2 = \mathbf{x}\,(W_1 W_2) = \mathbf{x}\,W
$$

You can stack a hundred layers: without a function in between, they are equivalent to one. And a single layer can draw only straight boundaries.

ReLU breaks this chain. Each neuron adds a **bend**, at the point where it goes from off to on. By adding many lines with one bend each, you can build any shape:

![Three neurons with ReLU and their sum](figures/bend.en.svg)

*Three neurons, three bends: the sum goes up, down and up again. With dozens of neurons the broken line follows any curve.*

This is what a famous result says, the **universal approximation theorem**: with enough hidden neurons, a network can get as close as you like to any continuous function (on a bounded interval). It says the right weights exist. It does not say how to find them: that is the job of training.

And why use several layers, if a single very large one is enough? Because each layer works on the shapes built by the previous one. In a network that recognises photos, the first layers find edges, the middle ones combine edges into eyes and wheels, the last ones put together faces and cars. Building in levels usually takes far fewer neurons.

### Many examples together

As in the first lesson, put the examples in a matrix $X$, one per row. The formulas stay identical. With a batch of 32 points and layers of 64 neurons, the shapes are:

| Stage | Operation | Shape of the result |
|---|---|--:|
| input | $X$ | 32 × 2 |
| first hidden layer | $H_1 = \text{ReLU}(X W_1 + b_1)$ | 32 × 64 |
| second hidden layer | $H_2 = \text{ReLU}(H_1 W_2 + b_2)$ | 32 × 64 |
| logits | $Z = H_2 W_3 + b_3$ | 32 × 3 |

When you write a network, keep a table like this next to the code. It finds most mistakes before you even run it.

### Going back with matrices

Your autograd worked on one number at a time. Here we write the backward pass directly on matrices: the rules are the same, but the computer is much faster.

**Start from the logits.** In the lesson on cross-entropy you found the handiest gradient in machine learning, probabilities minus right answer. With $n$ examples, where $P$ are the probabilities and $Y$ the answers in one-hot format:

$$
\delta = \frac{P - Y}{n}
$$

$\delta$ ("delta") has the same shape as the logits and says, for each example and each class, how we would like to change the score.

**Gradient of the weights.** A layer computes $Z = H W + b$. The weight $W_{jk}$ connects neuron $j$ to output $k$, and its effect is proportional to the value of neuron $j$. So you multiply that value by the delta of $k$, and add over all the examples. In matrix form:

$$
\frac{\partial L}{\partial W} = H^{\top} \delta \qquad\qquad \frac{\partial L}{\partial b} = \sum_{\text{examples}} \delta
$$

$H^{\top}$ is the transpose, with rows and columns swapped. A trick to avoid mistakes: **the gradient always has the same shape as the weights**. If $H$ is 32 × 64 and $\delta$ is 32 × 3, the only way to get 64 × 3 is $H^{\top}\delta$.

**Moving to the previous layer.** Delta goes through the weights in reverse, then through the ReLU, which lets the gradient pass only where the neuron was on:

$$
\delta_{\text{previous}} = (\delta\,W^{\top}) \odot [H > 0]
$$

$\odot$ is the element-by-element product, and $[H > 0]$ is 1 where the neuron was positive and 0 elsewhere. Then start again: gradient of the weights, one layer back, and so on until the input.

### Where to start: the initial weights

The initial weights must be random, otherwise all the neurons in a layer stay equal forever. But random **how large**? Each layer multiplies the values by its own weights. If it enlarges them a little, after twenty layers they are enormous. If it shrinks them a little, they are gone:

![The size of the values through twenty layers](figures/init.en.svg)

*Three initialisations of the same network, with 256 neurons per layer. Only the middle one keeps the values at the same size.*

The value that keeps the balance can be worked out. In a neuron with $n$ inputs you add $n$ random terms, and the variance of a sum is the sum of the variances: it grows $n$ times. ReLU turns off about half of the values, and halves the result. To make up for it, the standard deviation of the weights must be:

$$
\sigma = \sqrt{\frac{2}{n}}
$$

It is called **He initialisation**, after the researcher who proposed it. Biases can start from zero, because the weights are enough to make neurons different.

### Learning or memorising

A student can understand the subject, or learn by heart the answers to last year's exercises. On those exercises both get full marks. The difference shows only with new questions.

It is the same for a network. That is why some data are kept aside and **take no part in training**, the **test set**. The ability to work on new data is called **generalisation**, and when a model does much better on the training data than on new data we speak of **overfitting**.

![The two loss curves part ways](figures/overfitting.en.svg)

*The same network, but with only 90 very noisy points. The training loss keeps falling, the test loss reaches its minimum and then climbs back up.*

At first the two curves fall together: the network is learning the general shape. Then they part, because it starts chasing single points, errors included. Stopping when the test curve is at its lowest is called **early stopping**.

In a serious project there are three groups. If you use the test set to decide when to stop, you have used it to choose, and its score becomes optimistic (remember the luckiest of twenty, in the statistics lesson?). So choices are made on a third group, the **validation set**, and the test set is looked at only once, at the end.

## Build it

### Step 1: a forward pass with the numbers from the explanation

Before building the real network, let's check the sums done by hand.

```python
import numpy as np

def relu(z):
    return np.maximum(0, z)

x = np.array([[1.0, 2.0]])                                # one example, two numbers
W1 = np.array([[1.0, -1.0, 0.5], [0.5, 1.0, -1.0]])       # 2 inputs -> 3 neurons
b1 = np.array([0.0, -0.5, 1.0])
W2 = np.array([[1.0, -1.0], [0.5, 1.0], [-1.0, 2.0]])     # 3 neurons -> 2 classes

z1 = x @ W1 + b1
h1 = relu(z1)
logits = h1 @ W2
probs = np.exp(logits) / np.exp(logits).sum()
print("weighted sums", z1)
print("after ReLU   ", h1)
print("logits       ", logits)
print("probabilities", probs.round(3))
```
```text
weighted sums [[ 2.   0.5 -0.5]]
after ReLU    [[2.  0.5 0. ]]
logits        [[ 2.25 -1.5 ]]
probabilities [[0.977 0.023]]
```

### Step 2: the three spirals

Each point of a spiral has a distance from the centre (`radius`) and an angle that grows with the distance. The three classes start from different angles, and `noise` adds some disorder. `sin` and `cos` turn angle and distance into two coordinates. We create two groups with different seeds: one for training, one for testing.

```python
def spirals(per_class=200, classes=3, noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    points, labels = [], []
    for c in range(classes):
        radius = np.linspace(0.05, 1, per_class)
        angle = radius * 4 + c * 2 * np.pi / classes + rng.normal(0, noise, per_class)
        points.append(np.column_stack([radius * np.sin(angle), radius * np.cos(angle)]))
        labels.append(np.full(per_class, c))
    return np.concatenate(points), np.concatenate(labels)

X_train, y_train = spirals(seed=0)
X_test, y_test = spirals(seed=1)
print("training:", X_train.shape, " test:", X_test.shape, " classes:", np.unique(y_train))
```
```text
training: (600, 2)  test: (600, 2)  classes: [0 1 2]
```

### Step 3: the network

`MLP([2, 64, 64, 3])` creates a network with two inputs, two hidden layers of 64 neurons and three outputs. The initial weights follow the rule $\sqrt{2/n}$. The `forward` method applies the layers one after the other and keeps the intermediate values in `self.h`, because the backward pass will need them.

```python
class MLP:
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        pairs = list(zip(sizes, sizes[1:]))               # e.g. (2, 64), (64, 64), (64, 3)
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in pairs]
        self.b = [np.zeros(b) for a, b in pairs]

    def forward(self, X):
        self.h = [X]                                      # keep every layer: backward needs them
        for W, b in zip(self.W[:-1], self.b[:-1]):
            self.h.append(relu(self.h[-1] @ W + b))
        return self.h[-1] @ self.W[-1] + self.b[-1]       # no ReLU on the last layer

    def parameters(self):
        return self.W + self.b

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy(logits, y):
    return -np.log(softmax(logits)[np.arange(len(y)), y]).mean()

net = MLP([2, 64, 64, 3])
print("weights to train:", sum(p.size for p in net.parameters()))
start_loss = cross_entropy(net.forward(X_train), y_train)
print(f"loss before training {start_loss:.3f}   ln(3) = {np.log(3):.3f}")
```
```text
weights to train: 4547
loss before training 1.194   ln(3) = 1.099
```

4,547 weights: $2 \cdot 64 + 64$, plus $64 \cdot 64 + 64$, plus $64 \cdot 3 + 3$. The initial loss is close to $\ln 3$, as it should be for a network that knows nothing yet and has three classes to choose from. It is the check that costs nothing, from the lesson on cross-entropy.

### Step 4: the backward pass, with a check

The function follows the three formulas, from the last layer to the first. `insert(0, …)` puts each gradient at the top of the list, so in the end they are in the same order as the weights. Then the gradient check: on a small network we move each weight, one at a time, and compare.

```python
def backward(net, logits, y):
    n = len(y)
    delta = softmax(logits)
    delta[np.arange(n), y] -= 1                           # probabilities minus right answer
    delta /= n
    dW, db = [], []
    for layer in reversed(range(len(net.W))):
        dW.insert(0, net.h[layer].T @ delta)
        db.insert(0, delta.sum(axis=0))
        delta = (delta @ net.W[layer].T) * (net.h[layer] > 0)   # weights, then ReLU
    return dW + db

small = MLP([2, 5, 4, 3])
X, y = X_train[::60], y_train[::60]
grads = backward(small, small.forward(X), y)
worst = 0
for p, g in zip(small.parameters(), grads):
    for i in np.ndindex(p.shape):
        old = p[i]
        p[i] = old + 1e-5; up = cross_entropy(small.forward(X), y)
        p[i] = old - 1e-5; down = cross_entropy(small.forward(X), y)
        p[i] = old
        worst = max(worst, abs((up - down) / 2e-5 - g[i]))
print("largest difference from the measured gradient:", f"{worst:.1e}")
```
```text
largest difference from the measured gradient: 2.3e-11
```

A difference of around $10^{-11}$: the backward pass is right. Never skip this check when you write a backward pass by hand. A network with a slightly wrong gradient often learns anyway, only worse, and you might never notice.

### Step 5: training

At each epoch we shuffle the examples with `rng.permutation` and go through them in groups of 32. We train two models with the same code: one with no hidden layers (`[2, 3]`), which is the linear classifier, and the full network.

```python
def accuracy(net, X, y):
    return (net.forward(X).argmax(axis=1) == y).mean()

def train(net, X, y, X_new, y_new, epochs=200, batch_size=32, lr=0.1):
    rng, history = np.random.default_rng(0), []
    for epoch in range(epochs):
        order = rng.permutation(len(X))                   # a new random order every time
        for start in range(0, len(X), batch_size):
            pick = order[start:start + batch_size]
            grads = backward(net, net.forward(X[pick]), y[pick])
            for p, g in zip(net.parameters(), grads):
                p -= lr * g
        history.append((cross_entropy(net.forward(X), y),
                        cross_entropy(net.forward(X_new), y_new)))
    return history

linear, net = MLP([2, 3]), MLP([2, 64, 64, 3])
train(linear, X_train, y_train, X_test, y_test)
history = train(net, X_train, y_train, X_test, y_test)
for name, m in {"linear": linear, "network": net}.items():
    a, b = accuracy(m, X_train, y_train), accuracy(m, X_test, y_test)
    print(f"{name:8s} training {a:.1%}   test {b:.1%}")
```
```text
linear   training 55.8%   test 55.0%
network  training 100.0%   test 99.8%
```

55% against 99.8% on points never seen before. Look at what the two models drew:

![The decision regions of the two models](figures/regions.en.svg)

*The background colour is the model's answer at that point, stronger where it is more confident. The linear model cuts the plane into three slices, the network follows the spirals.*

Nobody explained to the network what a spiral is. It has 128 bends available, and training put them in the right places.

### Step 6: seeing overfitting

The same network, but in hard conditions: only 30 points per class, so scattered that the spirals mix. We measure the loss on the training points and on 900 new points.

```python
X_few, y_few = spirals(per_class=30, noise=0.7, seed=0)    # few and noisy points
X_new, y_new = spirals(per_class=300, noise=0.7, seed=1)

big = MLP([2, 64, 64, 3])
overfit = train(big, X_few, y_few, X_new, y_new, epochs=600)
for epoch in (10, 50, 200, 600):
    seen, new = overfit[epoch - 1]
    print(f"epoch {epoch:3d}   training loss {seen:.3f}   test loss {new:.3f}")

best = min(range(600), key=lambda e: overfit[e][1])
print(f"lowest test loss {overfit[best][1]:.3f}, at epoch {best + 1}")
print(f"at the end: training {accuracy(big, X_few, y_few):.1%}, test {accuracy(big, X_new, y_new):.1%}")
```
```text
epoch  10   training loss 0.781   test loss 0.868
epoch  50   training loss 0.548   test loss 0.714
epoch 200   training loss 0.209   test loss 0.606
epoch 600   training loss 0.106   test loss 0.889
lowest test loss 0.556, at epoch 163
at the end: training 95.6%, test 82.8%
```

Up to epoch 163 the network improves on both. Then the training loss keeps falling, while the test loss goes from 0.556 up to 0.889. In the end it gets 95.6% of the points it knows and only 82.8% of the new ones. The last 437 epochs were not useless: they were harmful.

Run it: `python learn.py run 13`.

## In production

### The same network in PyTorch

After writing it by hand, every line has a precise meaning:

```python
import torch
from torch import nn

model = nn.Sequential(
    nn.Linear(2, 64), nn.ReLU(),
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 3),                      # logits: no softmax here
)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()            # softmax included

for epoch in range(200):
    for x, y in loader:
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

`nn.Linear(2, 64)` is your pair `W` and `b`. The backward pass is missing because autograd takes care of it.

### How to fight overfitting

Usually, in order of effectiveness:

1. **more data**, including data obtained by modifying what you have, for example by rotating images;
2. **early stopping**: keep the weights from the moment the validation loss was lowest;
3. **weight decay**, which you saw in the previous lesson;
4. **dropout**: during training some neurons are switched off at random, so the network cannot rely too much on any one of them;
5. **a smaller model**, often the last choice: a large, well-controlled model usually works better.

### The recipe when a network does not learn

Follow this order, and stop at the first step that fails:

1. look at the data, by hand, with their labels;
2. check that the initial loss is close to $\ln K$;
3. try to make it learn ten examples by heart: the loss must get almost to zero;
4. train a very simple model as a reference, for example a linear one;
5. only at this point enlarge the network and tune the learning rate.

### Where this road leads

A language model is made of blocks, and in each of them there is a network like yours: two linear layers with an activation function in between. What is missing is a mechanism that lets words communicate with each other, **attention**. It is the topic of the next modules.

## Where it breaks

**You forget the ReLU between two layers.** The network trains without errors and behaves like a linear model. If your deep network does not beat the one with no hidden layers, check here first.

**You put a ReLU on the logits too.** No class can have a negative score any more, and when all the scores are negative they become zero: the gradient vanishes.

**Dead neurons.** If too high a learning rate pushes a neuron to be negative for every example, ReLU turns it off, the gradient is zero and it never comes back on. Lower the learning rate, or use variants such as GELU, which let a small signal through even below zero.

**You do not put inputs on the same scale.** If one column goes from 0 to 1 and another from 0 to 100,000, the second dominates every neuron. Standardise, using mean and standard deviation computed **only on the training set**.

**You judge by the training set.** 100% right answers on the training data say almost nothing. Always look at a group the model has not seen.

**You let information leak from test to training.** If the same photo, or two almost identical ones, appear in both groups, the score is false. It is called **data leakage**, and it is the most common reason why a model that is perfect in the lab fails in the real world.

## Key terms

| Term | What it means |
|---|---|
| Neuron | A weighted sum, plus a bias, followed by a function |
| Layer | A group of neurons looking at the same inputs |
| Hidden layer | A layer between the input and the output |
| MLP | A network where each neuron is connected to all those of the next layer |
| Activation function | The non-linear function applied after the weighted sum |
| ReLU | Lets positive values through, sets the others to zero |
| Logits | The output scores, before the softmax |
| Initialisation | The choice of the starting weights |
| Generalisation | The ability to work on data never seen before |
| Overfitting | Learning the training data by heart instead of the general rule |
| Training, validation, test set | The data for learning, for choosing and for the final verdict |
| Early stopping | Stopping when the loss on new data stops falling |
| Dropout | Switching off some neurons at random during training |
| Data leakage | Test information that ends up in training |

## Exercise: A network with weight decay, checked weight by weight

Compute the loss and the gradients of a network with one hidden layer and ReLU, like the one in the lesson, but with something new: a penalty for weights that are too large is added to the cross-entropy, half the sum of their squares, times a number of your choice. It is called **L2 regularisation** and is a close relative of weight decay. The penalty has its own derivative, to be added to the gradient of the weights (not to that of the biases).

If you get a sign wrong or forget a piece, the network often learns anyway, only worse. That is why the tests do not look at the right answers: they move each weight, one at a time, and check that your gradient is the true one.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 13
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Count the weights.** How many weights does a network `[784, 128, 10]` have, the typical one for recognising handwritten digits? Do the sum, then check with code. *Hint: do not forget the biases.*
2. **Without ReLU.** Remove the activation from the forward pass and fix the backward pass accordingly. How does the network do now? Compare it with the linear one. *Hint: in the backward pass, the part `(net.h[layer] > 0)` disappears.*
3. **How much is enough?** Train networks with 4, 8, 16, 32 and 64 neurons per layer, and plot the accuracy on the test set. From what point on does it stop improving? *Hint: use three seeds for each size.*
4. **Early stopping.** Change `train` so that it keeps a copy of the best weights and stops if the loss does not improve for 50 epochs. Use it on the case of step 6. How much do you gain? *Hint: to copy the weights use `p.copy()`, otherwise you save a reference that keeps changing.*

**Done when** you can rebuild the three backward formulas from memory, checking them with shapes, and your early-stopping version beats step 6 on the new points.

## Check your understanding

**1. You stack three linear layers with no function between them. What do you get?**

- **A.** A model more powerful than a single layer
- **B.** A model equivalent to a single linear layer
- **C.** An error

<details>
<summary>Answer</summary>

**B.** The product of three matrices is still a matrix. Without a non-linear function in between, depth adds nothing.

</details>

**2. A layer takes 64 numbers and produces 10. How many weights does it have, biases included?**

- **A.** 74
- **B.** 640
- **C.** 650

<details>
<summary>Answer</summary>

**C.** A 64 × 10 matrix, that is 640 weights, plus one bias for each of the 10 outputs.

</details>

**3. Why can't all the weights be initialised to zero?**

- **A.** Because the neurons in a layer would all be equal, and would stay equal forever
- **B.** Because NumPy does not allow it
- **C.** Because the loss would be negative

<details>
<summary>Answer</summary>

**A.** Same weights, same output, same gradient. Chance makes neurons different, so each learns something of its own.

</details>

**4. The training loss keeps falling, the test loss has started rising again. What is going on?**

- **A.** The learning rate is too low
- **B.** The model is learning the training examples by heart
- **C.** The test set is too large

<details>
<summary>Answer</summary>

**B.** It is overfitting. Stop when the test loss is lowest, or collect more data.

</details>

**5. What does ReLU do during the backward pass?**

- **A.** It zeroes all the gradients
- **B.** It doubles positive gradients
- **C.** It lets the gradient through where the neuron was on, and blocks it where it was off

<details>
<summary>Answer</summary>

**C.** Its derivative is 1 for positive values and 0 for the others. A neuron that is off does not learn from that example.

</details>

## Go deeper

- [TensorFlow Playground (interactive)](https://playground.tensorflow.org/)
- [3Blue1Brown: Neural networks](https://www.3blue1brown.com/topics/neural-networks)
- [CS231n: Putting it together](https://cs231n.github.io/neural-networks-case-study/)
- [Michael Nielsen: Neural Networks and Deep Learning (free book)](http://neuralnetworksanddeeplearning.com/)

---

[← 12. Optimisation: from gradient descent to Adam](../12-optimization/README.md) &nbsp;·&nbsp; [14. The training loop in PyTorch →](../14-pytorch-training-loop/README.md)
