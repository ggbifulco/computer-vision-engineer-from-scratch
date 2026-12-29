"""The guardian of a service: reference solution"""
import math


def budget_left(good, total, slo):
    """Share of the error budget still available: 1 = untouched, 0 = used up, negative = target missed. No requests: 1."""
    if not total:
        return 1.0
    return 1 - (total - good) / ((1 - slo) * total)


def burn_rate(errors, total, slo):
    """Share of errors divided by the share allowed. No requests: 0."""
    return errors / total / (1 - slo) if total else 0.0


def should_page(minutes, slo, long=60, short=5, threshold=14.4):
    """minutes: list of (errors, total), the last is now. True if both the last `long` and the last `short` minutes burn faster than threshold."""
    def window(n):
        errors, total = (sum(column) for column in zip(*minutes[-n:]))
        return burn_rate(errors, total, slo)
    return bool(minutes) and window(long) > threshold and window(short) > threshold


def percentile(times, q):
    """The smallest time within which at least a share q of the requests was answered. 0 < q <= 1."""
    return sorted(times)[math.ceil(q * len(times) - 1e-9) - 1]


def availability(parts):
    """parts: numbers (compulsory pieces) or lists of numbers (backups of one another: one is enough). They fail independently."""
    total = 1.0
    for p in parts:
        total *= 1 - math.prod(1 - x for x in p) if isinstance(p, list) else p
    return total


class RetryBudget:
    """Each new request adds `share` of credit, up to `most`. Each retry costs 1. It starts empty."""

    def __init__(self, share=0.1, most=10):
        self.share, self.most, self.credit = share, most, 0.0

    def request(self):
        """A new request has arrived."""
        self.credit = min(self.most, self.credit + self.share)

    def allow_retry(self):
        """True, and spends 1, if there is enough credit (allow 1e-9 of rounding). Otherwise False."""
        if self.credit < 1 - 1e-9:
            return False
        self.credit -= 1
        return True
