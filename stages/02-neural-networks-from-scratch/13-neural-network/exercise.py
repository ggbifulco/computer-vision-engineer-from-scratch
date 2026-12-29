"""A network with weight decay, checked weight by weight

Instructions in README.md. Check your work with: python learn.py check 13
"""
import numpy as np


def softmax_cross_entropy(logits, y):
    """Mean loss and its gradient with respect to logits (n, k). Must survive logits of 1000."""
    raise NotImplementedError("your turn")


def loss_and_grads(params, X, y, l2=0.0):
    """params: dict W1 (d, h), b1 (h,), W2 (h, k), b2 (k,).

    Network: relu(X W1 + b1) W2 + b2. Loss: cross-entropy + l2/2 * (|W1|² + |W2|²),
    biases are not regularised. Return (loss, dict of gradients with the same keys).
    """
    raise NotImplementedError("your turn")
