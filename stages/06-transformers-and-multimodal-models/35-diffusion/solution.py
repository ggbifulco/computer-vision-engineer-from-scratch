"""Flow matching: from noise to data in a straight line: reference solution"""
import torch


def training_pair(x1, x0, t):
    """Point and target velocity on the straight path from noise x0 (t = 0) to data x1 (t = 1).

    x (B, ...) any shape, t (B,). Return (x_t = (1 - t) x0 + t x1, velocity = x1 - x0).
    """
    s = t.reshape(-1, *[1] * (x1.dim() - 1))
    return (1 - s) * x0 + s * x1, x1 - x0


def guided(velocity, scale):
    """Turn velocity(x, t, cond) into a function (x, t, cond) with classifier-free guidance:
    v(None) + scale * (v(cond) - v(None)). With scale 1, or cond None, call velocity only once."""
    def wrapped(x, t, cond):
        if scale == 1 or cond is None:
            return velocity(x, t, cond)
        free = velocity(x, t, None)
        return free + scale * (velocity(x, t, cond) - free)
    return wrapped


@torch.no_grad()
def sample(velocity, x0, steps, cond=None, method="euler"):
    """Integrate dx/dt = velocity(x, t, cond) from t = 0 to 1 in equal steps; t is passed as a (B,) tensor.

    "euler": x += v(x, t) dt.   "midpoint": x += v(x + v(x, t) dt / 2, t + dt / 2) dt.
    """
    x, dt = x0, 1 / steps
    at = lambda value: torch.full((len(x0),), value, dtype=x0.dtype)
    for i in range(steps):
        t = i * dt
        v = velocity(x, at(t), cond)
        if method == "midpoint":
            v = velocity(x + v * dt / 2, at(t + dt / 2), cond)
        x = x + v * dt
    return x
