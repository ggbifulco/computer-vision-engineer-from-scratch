"""Backpropagation and autograd from scratch

Build in a hundred lines the engine that computes gradients on its own, the same one that sits inside PyTorch, and use it to train your first small network.
https://futureintelligence.space/academy/paths/computer-vision-engineer/gradients-autodiff
"""
x, y, z = 2.0, -3.0, 4.0

q = x * y                                    # forward: -6
s = q + z                                    # -2
loss = s ** 2                                # 4

dloss = 1.0                                  # backward: start from the end
ds = 2 * s * dloss
dq, dz = 1.0 * ds, 1.0 * ds                  # a sum passes the gradient on, unchanged
dx, dy = y * dq, x * dq                      # a product swaps the two values
print("loss", loss, "  dx", dx, " dy", dy, " dz", dz)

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
