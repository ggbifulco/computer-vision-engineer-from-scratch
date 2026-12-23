[Computer Vision Engineer from scratch](../../../README.md) / [Neural networks from scratch](../README.md)

# A complete neural network in NumPy

Forward pass, backprop and training on non-linear data, without a framework.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 100 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/06-neural-network/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/neural-network)

## Why you need it

A linear model separates data with a straight line. The world rarely cooperates. A neural network first learns to bend space, then draws the straight line in the bent space. Writing one by hand gives you the mental model you will use to read CNNs and transformers.

## How it works

A layer does two things: an affine transform `z = xW + b` and a non-linearity, for example `ReLU(z) = max(0, z)`. Stack several and each one works on features invented by the one before.

The backward pass follows the same path in reverse. A linear layer needs just three formulas: the weight gradient is `xᵀ · g`, the bias gradient is `g` summed over the batch, and what you pass back is `g · Wᵀ`. With softmax and cross-entropy the starting gradient is surprisingly simple: `probabilities - right answer`.

## Build it

Three interleaved spirals: impossible for a linear model, easy for a network with two hidden layers.

```python
import numpy as np
rng = np.random.default_rng(0)

def spirals(n=200, k=3):
    X, y = [], []
    for c in range(k):
        r = np.linspace(0.05, 1, n)
        t = 4 * r + c * 2 * np.pi / k + rng.normal(0, 0.15, n)
        X.append(np.c_[r * np.sin(t), r * np.cos(t)]); y += [c] * n
    return np.concatenate(X), np.array(y)

class MLP:
    def __init__(self, sizes):
        # He init keeps the variance stable through ReLU layers
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, x):
        self.inputs = []                        # what each layer saw, needed by backward
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            self.inputs.append(x)
            x = x @ W + b
            if i < len(self.W) - 1: x = np.maximum(0, x)
        return x                                # logits (batch, classes)

    def step(self, x, y, lr):
        z = self.forward(x)
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        loss = -np.log(p[np.arange(len(y)), y]).mean()
        g = p; g[np.arange(len(y)), y] -= 1; g /= len(y)
        for i in reversed(range(len(self.W))):
            x_in = self.inputs[i]
            g_prev = (g @ self.W[i].T) * (x_in > 0) if i > 0 else None
            self.W[i] -= lr * x_in.T @ g
            self.b[i] -= lr * g.sum(0)
            g = g_prev
        return loss

X, y = spirals()
order = rng.permutation(len(X)); X, y = X[order], y[order]
Xtr, ytr, Xte, yte = X[:480], y[:480], X[480:], y[480:]

for name, sizes in {"linear": [2, 3], "2 hidden layers": [2, 64, 64, 3]}.items():
    net = MLP(sizes)
    for epoch in range(400):
        for i in range(0, len(Xtr), 64):
            loss = net.step(Xtr[i:i+64], ytr[i:i+64], lr=0.2)
    acc = (net.forward(Xte).argmax(1) == yte).mean()
    print(f"{name:16s} test accuracy {acc:.2f}")
```

Run it: `python learn.py run 6`. On a laptop CPU it prints (times will differ):

```text
linear           test accuracy 0.58
2 hidden layers  test accuracy 1.00
```

## In production

In PyTorch this class is three lines of `nn.Sequential`. What stays yours are the choices: how many units, how much regularisation, when to stop. On tabular data, try gradient boosting before a network: it often wins with less work. Networks shine when the input is raw, like pixels, audio or text.

## Where it breaks

- **Unscaled inputs.** One feature between 0 and 1 beside another between 0 and 100,000 turns gradient descent into a zigzag. Standardise with the mean and deviation of the training set only.
- **Dead ReLUs.** With too high a learning rate some neurons land permanently in the negative zone and never recover.
- **Memorising instead of learning.** Perfect training accuracy, mediocre test accuracy: you need more data, weight decay or a smaller model.

## Exercise: Backpropagation you can prove correct

Compute loss and gradients of a two-layer ReLU network with L2 regularisation, by hand. A sign error here still "sort of trains", so the tests do not look at accuracy: they compare each gradient with finite differences.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 6
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Train the same class on a handwritten digits dataset (`sklearn.datasets.load_digits`). **Done when** you pass 95% on a test set never used to pick hyperparameters and have plotted the training and validation loss curves.

## Check your understanding

**1. What happens if you remove every non-linear activation from a deep network?**

- **A.** It becomes equivalent to one linear layer
- **B.** It learns faster
- **C.** It overflows

<details>
<summary>Answer</summary>

**A.** A product of matrices is a matrix: depth adds nothing.

</details>

**2. Why not initialise all weights to zero?**

- **A.** The loss would be negative
- **B.** Neurons in a layer would get the same gradient and stay identical
- **C.** It needs more memory

<details>
<summary>Answer</summary>

**B.** Without breaking symmetry, a hundred neurons are worth one.

</details>

## Go deeper

- [Neural Networks and Deep Learning, Michael Nielsen](http://neuralnetworksanddeeplearning.com/)
- [TensorFlow Playground](https://playground.tensorflow.org/)

---

[← 5. Gradients and autodiff from scratch](../05-gradients-autodiff/README.md) &nbsp;·&nbsp; [7. The PyTorch training loop, line by line →](../07-pytorch-training-loop/README.md)
