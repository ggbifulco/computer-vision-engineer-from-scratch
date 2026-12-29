"""Stop, resume, get the same curve

Instructions in README.md. Check your work with: python learn.py check 14
"""
import math

import torch


def learning_rate(step, base, warmup, total, floor=0.0):
    """Linear warm-up from base/warmup at step 0 to base at step warmup - 1, then cosine from base
    (at step warmup) down to floor (at step total and beyond)."""
    raise NotImplementedError("your turn")


class EarlyStopping:
    """Stop after `patience` evaluations in a row without an improvement larger than min_delta."""

    def __init__(self, patience, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.bad = math.inf, 0

    def update(self, loss):
        """Return (is_best, should_stop). A NaN never counts as an improvement."""
        raise NotImplementedError("your turn")


def save(path, model, optimizer, step):
    """Everything needed to continue as if nothing had happened, random generator included."""
    raise NotImplementedError("your turn")


def load(path, model, optimizer):
    """Restore in place and return the step."""
    raise NotImplementedError("your turn")
