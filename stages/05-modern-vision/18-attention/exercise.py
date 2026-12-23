"""The KV cache

Instructions in README.md. Check your work with: python learn.py check 18
"""
import numpy as np


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def causal_attention(x, Wq, Wk, Wv):
    """Single-head causal self-attention over x (T, d). Returns (T, d_v)."""
    raise NotImplementedError("your turn")


class CachedAttention:
    """Same result as causal_attention, fed a few tokens at a time."""

    def __init__(self, Wq, Wk, Wv):
        self.Wq, self.Wk, self.Wv = Wq, Wk, Wv
        self.k = np.empty((0, Wk.shape[1]))
        self.v = np.empty((0, Wv.shape[1]))

    def step(self, x_new):
        """x_new (t, d): the tokens after those already seen. Returns their outputs (t, d_v).

        With t > 1 (the prompt) a new token must still not see the ones after it.
        """
        raise NotImplementedError("your turn")
