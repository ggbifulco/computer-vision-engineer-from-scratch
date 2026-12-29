"""A network with weight decay, checked weight by weight: reference solution"""
import numpy as np


def softmax_cross_entropy(logits, y):
    """Mean loss and its gradient with respect to logits (n, k). Must survive logits of 1000."""
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z)
    log_p = z - np.log(p.sum(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    n = len(y)
    grad = p.copy()
    grad[np.arange(n), y] -= 1
    return -log_p[np.arange(n), y].mean(), grad / n


def loss_and_grads(params, X, y, l2=0.0):
    """params: dict W1 (d, h), b1 (h,), W2 (h, k), b2 (k,).

    Network: relu(X W1 + b1) W2 + b2. Loss: cross-entropy + l2/2 * (|W1|² + |W2|²),
    biases are not regularised. Return (loss, dict of gradients with the same keys).
    """
    h_in = X @ params["W1"] + params["b1"]
    h = np.maximum(h_in, 0)
    loss, d_out = softmax_cross_entropy(h @ params["W2"] + params["b2"], y)
    loss += l2 / 2 * ((params["W1"] ** 2).sum() + (params["W2"] ** 2).sum())
    d_h = d_out @ params["W2"].T * (h_in > 0)
    return loss, {
        "W2": h.T @ d_out + l2 * params["W2"], "b2": d_out.sum(0),
        "W1": X.T @ d_h + l2 * params["W1"], "b1": d_h.sum(0),
    }
