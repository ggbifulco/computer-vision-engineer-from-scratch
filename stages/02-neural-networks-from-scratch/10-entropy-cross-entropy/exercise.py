"""Grading a forecaster

Instructions in README.md. Check your work with: python learn.py check 10
"""
import numpy as np


def entropy(p):
    """Entropy in bits. Outcomes with probability zero add nothing."""
    raise NotImplementedError("your turn")


def kl_divergence(p, q):
    """KL divergence in bits of the forecast q from reality p.

    Outcomes with p = 0 add nothing. If something that happens (p > 0) was
    impossible for the forecast (q = 0), the result is infinity.
    """
    raise NotImplementedError("your turn")


def cross_entropy(logits, target, smoothing=0.0):
    """Mean cross-entropy (natural logarithm) of a classifier.

    logits is (n, k), target holds the n right classes. It must work with logits like 1000.
    With smoothing s, the right answer is no longer 1 and 0: it is s / k on every class,
    plus 1 - s on the right one.
    """
    raise NotImplementedError("your turn")


def perplexity(probabilities):
    """Perplexity of a language model, from the probability it gave to each word that really came next"""
    raise NotImplementedError("your turn")
