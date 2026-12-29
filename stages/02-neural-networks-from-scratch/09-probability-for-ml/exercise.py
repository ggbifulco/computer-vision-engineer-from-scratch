"""A complete spam filter

Instructions in README.md. Check your work with: python learn.py check 9
"""
import math
from collections import Counter


class NaiveBayes:
    """Multinomial naive Bayes over whitespace-separated, lower-cased words."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha  # Laplace smoothing

    def fit(self, texts, labels):
        """Store the counts you need and return self."""
        raise NotImplementedError("your turn")

    def log_word(self, word, c):
        """log P(word | c) = log((count + alpha) / (total words in c + alpha * vocabulary size))"""
        raise NotImplementedError("your turn")

    def predict_proba(self, text):
        """Dict class -> probability, summing to one. Words outside the vocabulary are ignored."""
        raise NotImplementedError("your turn")
