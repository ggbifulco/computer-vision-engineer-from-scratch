"""The KV cache: reference solution"""
import numpy as np


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def causal_attention(x, Wq, Wk, Wv):
    """Single-head causal self-attention over x (T, d). Returns (T, d_v)."""
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    scores = q @ k.T / np.sqrt(k.shape[-1])
    scores[np.triu_indices(len(x), 1)] = -np.inf
    return softmax(scores) @ v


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
        past, t = len(self.k), len(x_new)
        self.k = np.concatenate([self.k, x_new @ self.Wk])
        self.v = np.concatenate([self.v, x_new @ self.Wv])
        scores = x_new @ self.Wq @ self.k.T / np.sqrt(self.k.shape[-1])
        scores[np.triu(np.ones((t, past + t), bool), past + 1)] = -np.inf
        return softmax(scores) @ self.v
