"""Stop, resume, get the same curve: reference solution"""
import math

import torch


def learning_rate(step, base, warmup, total, floor=0.0):
    """Linear warm-up from base/warmup at step 0 to base at step warmup - 1, then cosine from base
    (at step warmup) down to floor (at step total and beyond)."""
    if step < warmup:
        return base * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (base - floor) * (1 + math.cos(math.pi * t)) / 2


class EarlyStopping:
    """Stop after `patience` evaluations in a row without an improvement larger than min_delta."""

    def __init__(self, patience, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.bad = math.inf, 0

    def update(self, loss):
        """Return (is_best, should_stop). A NaN never counts as an improvement."""
        if loss < self.best - self.min_delta:
            self.best, self.bad = loss, 0
            return True, False
        self.bad += 1
        return False, self.bad >= self.patience


def save(path, model, optimizer, step):
    """Everything needed to continue as if nothing had happened, random generator included."""
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                "rng": torch.get_rng_state()}, path)


def load(path, model, optimizer):
    """Restore in place and return the step."""
    state = torch.load(path, weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    return state["step"]
