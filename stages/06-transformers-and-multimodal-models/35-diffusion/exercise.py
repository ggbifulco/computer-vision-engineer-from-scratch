"""Flow matching: from noise to data in a straight line

Instructions in README.md. Check your work with: python learn.py check 35
"""
import torch


def training_pair(x1, x0, t):
    """Point and target velocity on the straight path from noise x0 (t = 0) to data x1 (t = 1).

    x (B, ...) any shape, t (B,). Return (x_t = (1 - t) x0 + t x1, velocity = x1 - x0).
    """
    raise NotImplementedError("your turn")


def guided(velocity, scale):
    """Turn velocity(x, t, cond) into a function (x, t, cond) with classifier-free guidance:
    v(None) + scale * (v(cond) - v(None)). With scale 1, or cond None, call velocity only once."""
    raise NotImplementedError("your turn")


@torch.no_grad()
def sample(velocity, x0, steps, cond=None, method="euler"):
    """Integrate dx/dt = velocity(x, t, cond) from t = 0 to 1 in equal steps; t is passed as a (B,) tensor.

    "euler": x += v(x, t) dt.   "midpoint": x += v(x + v(x, t) dt / 2, t + dt / 2) dt.
    """
    raise NotImplementedError("your turn")
