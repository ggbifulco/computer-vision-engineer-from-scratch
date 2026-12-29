"""A complete spam filter: reference solution"""
import math
from collections import Counter


class NaiveBayes:
    """Multinomial naive Bayes over whitespace-separated, lower-cased words."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha  # Laplace smoothing

    def fit(self, texts, labels):
        """Store the counts you need and return self."""
        self.classes = sorted(set(labels))
        self.prior = {c: labels.count(c) / len(labels) for c in self.classes}
        self.counts = {c: Counter() for c in self.classes}
        for text, label in zip(texts, labels):
            self.counts[label].update(text.lower().split())
        self.vocab = set().union(*self.counts.values())
        self.total = {c: sum(self.counts[c].values()) for c in self.classes}
        return self

    def log_word(self, word, c):
        """log P(word | c) = log((count + alpha) / (total words in c + alpha * vocabulary size))"""
        return math.log((self.counts[c][word] + self.alpha) / (self.total[c] + self.alpha * len(self.vocab)))

    def predict_proba(self, text):
        """Dict class -> probability, summing to one. Words outside the vocabulary are ignored."""
        words = [w for w in text.lower().split() if w in self.vocab]
        score = {c: math.log(self.prior[c]) + sum(self.log_word(w, c) for w in words) for c in self.classes}
        top = max(score.values())  # subtract the maximum before exponentiating
        exp = {c: math.exp(s - top) for c, s in score.items()}
        return {c: v / sum(exp.values()) for c, v in exp.items()}
