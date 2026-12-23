[Computer Vision Engineer from scratch](../../../README.md) / [Neural networks from scratch](../README.md)

# Gradients and autodiff from scratch

An automatic differentiation engine in 50 lines: the same principle as PyTorch.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 100 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/05-gradients-autodiff/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/gradients-autodiff)

## Why you need it

Training means answering one question millions of times: "if I nudge this weight, does the loss go up or down, and by how much?". Autodiff answers for all weights at once, at a small multiple of the cost of the forward pass. Build it once and no framework is mysterious again.

## How it works

Each simple operation knows its own local derivative. As you compute forwards, you record who produced what: a graph appears. Then you walk it backwards, and each node multiplies the gradient it receives by its local derivative and hands it to its inputs. That is the chain rule, applied node by node.

Gradient descent uses the result: `weight -= learning_rate * gradient`. The learning rate is the step length. Too short and you never arrive, too long and you fly off.

## Build it

The full engine, checked against finite differences, then used to recover the parameters of a line.

```python
import math

class Value:
    def __init__(self, data, parents=(), backward=lambda g: ()):
        self.data, self.grad = float(data), 0.0
        self.parents, self._backward = parents, backward

    def _wrap(x): return x if isinstance(x, Value) else Value(x)

    def __add__(self, o):
        o = Value._wrap(o)
        return Value(self.data + o.data, (self, o), lambda g: (g, g))

    def __mul__(self, o):
        o = Value._wrap(o)
        return Value(self.data * o.data, (self, o), lambda g: (g * o.data, g * self.data))

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, (self,), lambda g: (g * (1 - t * t),))

    __radd__, __rmul__ = __add__, __mul__
    def __sub__(self, o): return self + Value._wrap(o) * -1

    def backward(self):
        order, seen = [], set()
        def visit(v):                       # topological order: inputs before outputs
            if id(v) in seen: return
            seen.add(id(v))
            for p in v.parents: visit(p)
            order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            for p, g in zip(v.parents, v._backward(v.grad)):
                p.grad += g                 # sum over all paths

def f(a, b): return (a * b + a).tanh() * a

a, b = Value(0.5), Value(-0.3)
f(a, b).backward()
h = 1e-6
numeric = (f(Value(0.5 + h), b).data - f(Value(0.5 - h), b).data) / (2 * h)
print(f"autodiff {a.grad:.6f}   finite differences {numeric:.6f}")
assert abs(a.grad - numeric) < 1e-6

# Fit y = 3x + 1 by gradient descent
data = [(x / 5, 3 * x / 5 + 1) for x in range(-5, 6)]
w, c = Value(0.0), Value(0.0)
for step in range(200):
    loss = Value(0.0)
    for x, y in data:
        err = w * x + c - y
        loss = loss + err * err * (1 / len(data))
    w.grad = c.grad = 0.0                   # forget the previous step
    loss.backward()
    w.data -= 0.3 * w.grad
    c.data -= 0.3 * c.grad
print(f"w={w.data:.3f}  c={c.data:.3f}  loss={loss.data:.2e}")
```

Run it: `python learn.py run 5`. On a laptop CPU it prints (times will differ):

```text
autodiff 0.646774   finite differences 0.646774
w=3.000  c=1.000  loss=2.66e-31
```

## In production

PyTorch does the same on tensors instead of single numbers, with derivatives written in C++ and CUDA. Almost nobody uses plain descent to update weights: AdamW keeps a moving average of gradients and adapts the step for each parameter. The finite-difference check remains the right test whenever you write a custom operation: it is called `torch.autograd.gradcheck`.

## Where it breaks

- **Gradients not reset.** They accumulate from one step to the next. In PyTorch it is the classic forgotten `zero_grad()`.
- **Vanishing gradients.** The derivative of `tanh` is at most 1 and usually much less: twenty layers in a row multiply small numbers and the first layers stop learning.
- **Non-differentiable operations.** `argmax` and rounding cut the graph. The code runs, the gradient is zero.

## Exercise: Extend the engine: exp, log, powers

The engine below knows only addition and multiplication. Add `exp`, `log` and constant powers, each with its local derivative, then build a sigmoid from them. The tests compare every gradient with finite differences, the same check you should use on your own code.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 5
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Add `exp`, `log` and power to `Value`, then express a sigmoid using only those. **Done when** each operation passes the finite-difference check at five or more random points.

## Check your understanding

**1. Why does backward use `grad +=` rather than `grad =`?**

- **A.** For speed
- **B.** A value used several times receives a contribution from each path
- **C.** To avoid overflow

<details>
<summary>Answer</summary>

**B.** The chain rule sums the contributions of every path leading to the output.

</details>

**2. The loss oscillates and then turns NaN. First move?**

- **A.** Add layers
- **B.** More epochs
- **C.** Lower the learning rate

<details>
<summary>Answer</summary>

**C.** Steps that are too long jump over the minimum and bounce ever higher.

</details>

## Go deeper

- [Andrej Karpathy: micrograd](https://github.com/karpathy/micrograd)
- [PyTorch: Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)

---

[← 4. Camera geometry](../../01-seeing-like-a-machine/04-camera-geometry/README.md) &nbsp;·&nbsp; [6. A complete neural network in NumPy →](../06-neural-network/README.md)
