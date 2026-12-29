"""Probability: reasoning under uncertainty

Distributions, expected value, conditional probability and Bayes' theorem, all the way to writing a spam filter and seeing how an LLM picks the next word.
https://futureintelligence.space/academy/paths/computer-vision-engineer/probability-for-ml
"""
import numpy as np
rng = np.random.default_rng(0)

rolls = rng.integers(1, 7, size=100_000)          # a die: whole numbers from 1 to 6
for n in (10, 100, 1000, 100_000):
    print(f"after {n:>7,} rolls: share of sixes {(rolls[:n] == 6).mean():.3f}")

values, p = np.arange(1, 7), np.full(6, 1 / 6)
mean = (values * p).sum()
variance = ((values - mean) ** 2 * p).sum()
print(f"formula:  mean {mean:.2f}, standard deviation {variance ** 0.5:.2f}")
print(f"measured: mean {rolls.mean():.2f}, standard deviation {rolls.std():.2f}")

def bayes(prior, sensitivity, false_alarm):
    positive = sensitivity * prior + false_alarm * (1 - prior)   # every way to test positive
    return sensitivity * prior / positive

print(f"formula: {bayes(0.01, 0.90, 0.09):.3f}")

people = 1_000_000
ill = rng.random(people) < 0.01
positive = np.where(ill, rng.random(people) < 0.90, rng.random(people) < 0.09)
print(f"simulation: {ill[positive].mean():.3f}")

second = bayes(bayes(0.01, 0.90, 0.09), 0.90, 0.09)                # a second positive test
print(f"after a second positive test: {second:.3f}")

heights = rng.normal(loc=170, scale=8, size=100_000)   # mean 170 cm, standard deviation 8
for k in (1, 2, 3):
    inside = np.abs(heights - 170) < k * 8
    print(f"within {k} standard deviations: {inside.mean():.1%}")

flips = np.array([1, 1, 0, 1, 1, 0, 1, 1, 0, 1])                   # 7 heads, 3 tails
guesses = np.linspace(0.01, 0.99, 99)

log_likelihood = flips.sum() * np.log(guesses) + (1 - flips).sum() * np.log(1 - guesses)
print("most plausible p:", guesses[log_likelihood.argmax()].round(2))
for p in (0.5, 0.7, 0.9):
    print(f"p = {p}: these ten flips have probability {p ** 7 * (1 - p) ** 3:.6f}")

from collections import Counter

spam = ["win a free prize", "free prize now", "win money now"]
normal = ["meeting now", "lunch at noon", "free for lunch"]
vocabulary = {w for text in spam + normal for w in text.split()}

def word_probabilities(texts):
    counts = Counter(w for text in texts for w in text.split())
    total = sum(counts.values()) + len(vocabulary)   # +1 for each word of the vocabulary
    return {w: (counts[w] + 1) / total for w in vocabulary}

p_spam, p_normal = word_probabilities(spam), word_probabilities(normal)
print("P(free | spam)   =", round(p_spam["free"], 3))
print("P(free | normal) =", round(p_normal["free"], 3))

def spam_probability(text):
    known = [w for w in text.split() if w in vocabulary]
    s = np.log(0.5) + sum(np.log(p_spam[w]) for w in known)        # log(prior) + sum of logs
    n = np.log(0.5) + sum(np.log(p_normal[w]) for w in known)
    return 1 / (1 + np.exp(n - s))

for text in ("free money", "lunch meeting", "free lunch"):
    print(f"{text:14s} spam with probability {spam_probability(text):.2f}")

words = ["floor", "sofa", "roof", "moon"]                          # "the cat sleeps on the ..."
p = np.array([0.35, 0.45, 0.15, 0.05])

drawn = rng.choice(words, size=10_000, p=p)
print("always the most likely:", words[p.argmax()])
print("first ten draws:", " ".join(drawn[:10]))
print({w: round(float((drawn == w).mean()), 3) for w in words})
