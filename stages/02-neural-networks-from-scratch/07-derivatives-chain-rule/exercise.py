"""The gradients of a neuron, computed and checked

Instructions in README.md. Check your work with: python learn.py check 7
"""
import numpy as np


def numerical_gradient(f, x, h=1e-5):
    """Gradient of f at x, measured with (f(x + h) - f(x - h)) / 2h, one number at a time.

    x is an array of any shape and the result has the same shape. f takes an array
    and returns a number. When you finish, x must hold the values it had at the start.
    """
    raise NotImplementedError("your turn")


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def neuron_loss(w, b, X, t):
    """Mean of (sigmoid(X @ w + b) - t)² over the examples. X is (n, d), w is (d,), t is (n,)"""
    return ((sigmoid(X @ w + b) - t) ** 2).mean()


def neuron_gradients(w, b, X, t):
    """Gradients (dw, db) of neuron_loss, computed with the chain rule. dw is (d,), db is a number."""
    raise NotImplementedError("your turn")


def relative_error(a, b):
    """Largest |a - b| / max(|a|, |b|) over the elements; where both are zero the error is 0."""
    raise NotImplementedError("your turn")
