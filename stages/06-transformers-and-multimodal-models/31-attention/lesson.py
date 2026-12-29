"""Attention: how words influence each other

The mechanism at the heart of every LLM, built one step at a time: query, key, value, causal mask, multiple heads, position and KV cache.
https://futureintelligence.space/academy/paths/computer-vision-engineer/attention
"""
import numpy as np

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

#                    nature money
words = {"river": [2.0, 0.0], "bank": [1.0, 1.0], "loan": [0.0, 2.0]}

for sentence in ("river bank", "bank loan"):
    X = np.array([words[w] for w in sentence.split()])
    weights = softmax(X @ X.T)                       # how much each word looks at the others
    mixed = weights @ X                              # weighted average of the vectors
    i = sentence.split().index("bank")
    print(f"{sentence!r}: weights of 'bank' {weights[i].round(2)}, new vector {mixed[i].round(2)}")

rng = np.random.default_rng(0)
n, d, dk = 4, 8, 4                                   # 4 tokens, 8 numbers each, queries of 4
X = rng.normal(size=(n, d))
Wq, Wk, Wv = (rng.normal(0, d ** -0.5, (d, dk)) for _ in range(3))

Q, K, V = X @ Wq, X @ Wk, X @ Wv
scores = Q @ K.T / np.sqrt(dk)
weights = softmax(scores)
out = weights @ V
print("Q", Q.shape, " scores", scores.shape, " out", out.shape)
print("weights, one row per token:\n", weights.round(2))
print("each row adds up to", weights.sum(axis=1).round(6))

for d_model in (4, 64, 1024):
    q, k = rng.normal(size=(2000, d_model)), rng.normal(size=(2000, 10, d_model))
    raw = np.einsum("nd,nkd->nk", q, k)              # one query against ten keys, 2,000 times
    top = lambda s: softmax(s).max(axis=1).mean()
    print(f"d = {d_model:4d}   spread of the scores {raw.std():5.1f}   "
          f"largest weight {top(raw):.2f}, after dividing {top(raw / np.sqrt(d_model)):.2f}")

hidden = np.triu(np.ones((n, n), bool), k=1)         # True above the diagonal: the future
masked = np.where(hidden, -np.inf, scores)
print(softmax(masked).round(2))

class MultiHeadAttention:
    def __init__(self, d, heads, rng):
        assert d % heads == 0
        self.heads, self.dk = heads, d // heads
        self.Wq, self.Wk, self.Wv, self.Wo = (rng.normal(0, d ** -0.5, (d, d)) for _ in range(4))

    def split(self, x):                              # (n, d) -> (heads, n, dk)
        return x.reshape(len(x), self.heads, self.dk).transpose(1, 0, 2)

    def __call__(self, x):
        q, k, v = (self.split(x @ W) for W in (self.Wq, self.Wk, self.Wv))
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(self.dk)               # (heads, n, n)
        future = np.triu(np.ones((len(x), len(x)), bool), k=1)
        weights = softmax(np.where(future, -np.inf, scores))
        joined = (weights @ v).transpose(1, 0, 2).reshape(x.shape)         # heads side by side
        return joined @ self.Wo, weights

attention = MultiHeadAttention(d=32, heads=4, rng=rng)
x = rng.normal(size=(6, 32))                         # 6 tokens of 32 numbers
out, w = attention(x)
print("output", out.shape, " weights", w.shape)

changed = x.copy()
changed[5] += 10                                     # tamper with the last token
out2, _ = attention(changed)
print("first five unchanged:", np.allclose(out[:5], out2[:5]))
print("last one changed:    ", not np.allclose(out[5], out2[5]))

def rotate(x, positions, base=10000.0):
    half = x.shape[-1] // 2
    speed = base ** (-np.arange(half) / half)        # the first pairs turn fast, the last slowly
    angle = positions[:, None] * speed
    a, b = x[:, :half], x[:, half:]
    return np.concatenate([a * np.cos(angle) - b * np.sin(angle),
                           a * np.sin(angle) + b * np.cos(angle)], axis=1)

no_mask = lambda x: softmax(x @ x.T) @ x
x = rng.normal(size=(3, 8))
print("same result with the words reversed:", np.allclose(no_mask(x)[::-1], no_mask(x[::-1])))

q, k = rng.normal(size=(1, 8)), rng.normal(size=(1, 8))
for pq, pk in ((5, 2), (105, 102), (5, 4)):
    score = (rotate(q, np.array([pq])) @ rotate(k, np.array([pk])).T).item()
    print(f"query at {pq:3d}, key at {pk:3d}: score {score:.4f}")
