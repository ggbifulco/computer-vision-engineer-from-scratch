"""The gradients of a neuron, computed and checked: reference solution"""
import numpy as np


def numerical_gradient(f, x, h=1e-5):
    """Gradient of f at x, measured with (f(x + h) - f(x - h)) / 2h, one number at a time.

    x is an array of any shape and the result has the same shape. f takes an array
    and returns a number. When you finish, x must hold the values it had at the start.
    """
    x = np.array(x, dtype=float)  # a copy: the caller's array is never touched
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + h
        up = f(x)
        x[i] = old - h
        down = f(x)
        x[i] = old
        grad[i] = (up - down) / (2 * h)
    return grad


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def neuron_loss(w, b, X, t):
    """Mean of (sigmoid(X @ w + b) - t)² over the examples. X is (n, d), w is (d,), t is (n,)"""
    return ((sigmoid(X @ w + b) - t) ** 2).mean()


def neuron_gradients(w, b, X, t):
    """Gradients (dw, db) of neuron_loss, computed with the chain rule. dw is (d,), db is a number."""
    y = sigmoid(X @ w + b)
    dz = 2 * (y - t) / len(t) * y * (1 - y)  # from the loss back to the weighted sum
    return X.T @ dz, dz.sum()


def relative_error(a, b):
    """Largest |a - b| / max(|a|, |b|) over the elements; where both are zero the error is 0."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    size = np.maximum(np.abs(a), np.abs(b))
    return float((np.abs(a - b) / np.where(size == 0, 1, size)).max())
