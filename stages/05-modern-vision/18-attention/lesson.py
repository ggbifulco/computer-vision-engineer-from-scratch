"""Attention, one tensor at a time

Query, key, value, causal mask and multiple heads: the heart of every transformer.
https://futureintelligence.space/academy/paths/computer-vision-engineer/attention
"""
import numpy as np
rng = np.random.default_rng(0)

def softmax(z):
    z = np.exp(z - z.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)

class MultiHeadAttention:
    def __init__(self, d, heads):
        assert d % heads == 0
        self.h, self.dk = heads, d // heads
        self.Wq, self.Wk, self.Wv, self.Wo = (rng.normal(0, d ** -0.5, (d, d)) for _ in range(4))

    def split(self, x):                                   # (n, d) -> (heads, n, dk)
        return x.reshape(len(x), self.h, self.dk).transpose(1, 0, 2)

    def __call__(self, x, causal=True):
        q, k, v = (self.split(x @ W) for W in (self.Wq, self.Wk, self.Wv))
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(self.dk)       # (heads, n, n)
        if causal:
            n = len(x)
            scores[:, np.triu(np.ones((n, n), bool), 1)] = -np.inf  # hide the future
        w = softmax(scores)
        out = (w @ v).transpose(1, 0, 2).reshape(x.shape)           # glue heads back
        return out @ self.Wo, w

attn = MultiHeadAttention(d=32, heads=4)
x = rng.normal(size=(6, 32))                              # 6 tokens
out, w = attn(x)
assert np.allclose(w.sum(-1), 1)

changed = x.copy(); changed[5] += 10                      # tamper with the last token
out2, _ = attn(changed)
print("past untouched :", np.allclose(out[:5], out2[:5]))
print("last one moved :", not np.allclose(out[5], out2[5]))
print("head 0 weights\n", w[0].round(2))
