"""Entropy and cross-entropy: measuring surprise

How much an event surprises us, how uncertain a situation is, and what wrong predictions cost. This is where the loss used to train almost every model comes from.
https://futureintelligence.space/academy/paths/computer-vision-engineer/entropy-cross-entropy
"""
import numpy as np

def surprise(p):
    return np.log2(1 / p)                 # in bits

events = {"certain": 1, "heads": 1/2, "a card of hearts": 1/4, "a six": 1/6, "one in a thousand": 1/1000}
for event, p in events.items():
    print(f"{event:18s} p = {p:.3f}   surprise {surprise(p):5.2f} bits")

def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]                          # what never happens adds nothing
    return -(p * np.log2(p)).sum()

print("fair coin       ", entropy([0.5, 0.5]))
print("rigged coin     ", entropy([0.9, 0.1]).round(3))
print("always heads    ", abs(entropy([1.0, 0.0])))
print("fair die        ", entropy(np.full(6, 1 / 6)).round(3))
print("weather, 4 kinds", entropy([1/2, 1/4, 1/8, 1/8]))

rng = np.random.default_rng(0)
codes = {"sun": "0", "cloud": "10", "rain": "110", "snow": "111"}
days = rng.choice(list(codes), size=10_000, p=[1/2, 1/4, 1/8, 1/8])
message = "".join(codes[d] for d in days)
print("first days:", *days[:5], "->", "".join(codes[d] for d in days[:5]))
print("bits per day:", len(message) / len(days), "  with 2 fixed bits: 2.0")

def cross_entropy(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    return -(p[p > 0] * np.log2(q[p > 0])).sum()

real = [1/2, 1/4, 1/8, 1/8]
forecasts = {"perfect": real, "all equal": [1/4] * 4, "expects snow": [1/8, 1/8, 1/4, 1/2]}
for name, forecast in forecasts.items():
    ce = cross_entropy(real, forecast)
    print(f"{name:13s} cross-entropy {ce:.3f}   wasted (KL) {ce - entropy(real):.3f}")

def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

logits = np.array([[4.0, 0.0, 0.0],       # sure, and right
                   [0.0, 0.0, 0.0],       # no idea
                   [0.0, 6.0, 0.0]])      # sure, and wrong
target = np.array([0, 0, 0])              # the right class is always the first

loss = -log_softmax(logits)[np.arange(3), target]
print("loss of each example:", loss.round(3), "  mean", loss.mean().round(3))

def mean_loss(z):
    return -log_softmax(z)[np.arange(len(z)), target].mean()

gradient = np.exp(log_softmax(logits))
gradient[np.arange(3), target] -= 1       # probabilities minus right answer
gradient /= len(logits)

h, measured = 1e-5, np.zeros_like(logits)
for i in np.ndindex(logits.shape):
    step = np.zeros_like(logits); step[i] = h
    measured[i] = (mean_loss(logits + step) - mean_loss(logits - step)) / (2 * h)
print("largest difference:", f"{np.abs(gradient - measured).max():.1e}")
print("gradient of the wrong answer:", gradient[2].round(3))

from collections import Counter

text = ("the cat sleeps on the sofa and the dog sleeps on the floor "
        "the cat eats and the dog eats and the cat sleeps ") * 3
words = text.split()
count, pairs = Counter(words), Counter(zip(words, words[1:]))
V = len(count)

models = {
    "all words equal":      lambda a, b: 1 / V,
    "word frequency":       lambda a, b: count[b] / len(words),
    "given the word before": lambda a, b: pairs[a, b] / count[a],
}
for name, model in models.items():
    loss = -np.mean([np.log(model(a, b)) for a, b in zip(words, words[1:])])
    print(f"{name:22s} cross-entropy {loss:.3f}   perplexity {np.exp(loss):.2f}")
