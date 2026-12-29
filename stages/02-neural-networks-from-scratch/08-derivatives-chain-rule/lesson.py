"""Derivatives, gradients and the chain rule

How to measure the effect of a small change, and how to follow it through many functions in a row. It is the maths that lets a model learn.
https://futureintelligence.space/academy/paths/computer-vision-engineer/derivatives-chain-rule
"""
def f(x):
    return x ** 2

for h in (1, 0.1, 0.01, 0.0001):
    print(f"h = {h:<7} slope = {(f(3 + h) - f(3)) / h:.4f}")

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

g = numerical_gradient(hill, p)
g = g / np.linalg.norm(g)
print("height now", hill(p))
for degrees in (0, 45, 90, 135, 180):
    a = np.radians(degrees)
    rotate = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    change = hill(p + 0.01 * rotate @ g) - hill(p)
    print(f"step at {degrees:3d} degrees from the gradient: change {change:+.4f}")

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

for step in range(1, 201):
    y = sigmoid(w * x + b)
    slope = 2 * (y - target) * y * (1 - y)
    w -= 1.0 * slope * x                       # against the gradient: downhill
    b -= 1.0 * slope
    if step in (1, 10, 200):
        print(f"step {step:3d}: w = {w:.2f}  b = {b:.2f}  loss = {loss_of([w, b]):.4f}")
