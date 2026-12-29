"""Grading a forecaster: reference solution"""
import numpy as np


def entropy(p):
    """Entropy in bits. Outcomes with probability zero add nothing."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float((p * np.log2(1 / p)).sum())


def kl_divergence(p, q):
    """KL divergence in bits of the forecast q from reality p.

    Outcomes with p = 0 add nothing. If something that happens (p > 0) was
    impossible for the forecast (q = 0), the result is infinity.
    """
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    happens = p > 0
    if (q[happens] == 0).any():
        return float("inf")
    return float((p[happens] * np.log2(p[happens] / q[happens])).sum())


def cross_entropy(logits, target, smoothing=0.0):
    """Mean cross-entropy (natural logarithm) of a classifier.

    logits is (n, k), target holds the n right classes. It must work with logits like 1000.
    With smoothing s, the right answer is no longer 1 and 0: it is s / k on every class,
    plus 1 - s on the right one.
    """
    logits = np.asarray(logits, dtype=float)
    z = logits - logits.max(axis=1, keepdims=True)
    log_q = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    right = log_q[np.arange(len(target)), target]
    return float(-((1 - smoothing) * right + smoothing * log_q.mean(axis=1)).mean())


def perplexity(probabilities):
    """Perplexity of a language model, from the probability it gave to each word that really came next"""
    return float(np.exp(-np.log(np.asarray(probabilities, dtype=float)).mean()))
