"""Your own optimizer, piece by piece

Instructions in README.md. Check your work with: python learn.py check 12
"""
import math

import numpy as np


class SGD:
    def __init__(self, params, lr, momentum=0.0):
        self.params, self.lr, self.momentum = params, lr, momentum
        self.velocity = [np.zeros_like(p) for p in params]

    def step(self, grads):
        """velocity = momentum * velocity + gradient, then p = p - lr * velocity. Change the arrays in place."""
        raise NotImplementedError("your turn")


class AdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.params, self.lr, self.betas, self.eps, self.weight_decay = params, lr, betas, eps, weight_decay
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        """One AdamW step, in place.

        Update m and v, correct them with 1 - beta**t (t is 1 at the first step), and move the
        weights. Weight decay takes away lr * weight_decay * p, using p before the update.
        """
        raise NotImplementedError("your turn")


def cosine_schedule(step, total, warmup, peak, final=0.0):
    """Learning rate at a step: from 0 to peak in a straight line during warmup,
    then down to final along a cosine. After total it stays at final."""
    raise NotImplementedError("your turn")


def clip_gradients(grads, max_norm):
    """Return (new_grads, norm). norm is the length of all the gradients seen as one long vector.

    If it is above max_norm, scale every array by the same factor so that the total becomes max_norm.
    Do not change the arrays you receive.
    """
    raise NotImplementedError("your turn")
