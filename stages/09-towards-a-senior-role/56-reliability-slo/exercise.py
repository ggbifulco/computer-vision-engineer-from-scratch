"""The guardian of a service

Instructions in README.md. Check your work with: python learn.py check 56
"""
import math


def budget_left(good, total, slo):
    """Share of the error budget still available: 1 = untouched, 0 = used up, negative = target missed. No requests: 1."""
    raise NotImplementedError("your turn")


def burn_rate(errors, total, slo):
    """Share of errors divided by the share allowed. No requests: 0."""
    raise NotImplementedError("your turn")


def should_page(minutes, slo, long=60, short=5, threshold=14.4):
    """minutes: list of (errors, total), the last is now. True if both the last `long` and the last `short` minutes burn faster than threshold."""
    raise NotImplementedError("your turn")


def percentile(times, q):
    """The smallest time within which at least a share q of the requests was answered. 0 < q <= 1."""
    raise NotImplementedError("your turn")


def availability(parts):
    """parts: numbers (compulsory pieces) or lists of numbers (backups of one another: one is enough). They fail independently."""
    raise NotImplementedError("your turn")


class RetryBudget:
    """Each new request adds `share` of credit, up to `most`. Each retry costs 1. It starts empty."""

    def __init__(self, share=0.1, most=10):
        self.share, self.most, self.credit = share, most, 0.0

    def request(self):
        """A new request has arrived."""
        raise NotImplementedError("your turn")

    def allow_retry(self):
        """True, and spends 1, if there is enough credit (allow 1e-9 of rounding). Otherwise False."""
        raise NotImplementedError("your turn")
