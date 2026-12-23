"""Gradients and autodiff from scratch

An automatic differentiation engine in 50 lines: the same principle as PyTorch.
https://futureintelligence.space/academy/paths/computer-vision-engineer/gradients-autodiff
"""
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
