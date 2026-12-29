"""Reading a profile and finding the limit

Instructions in README.md. Check your work with: python learn.py check 55
"""
from collections import Counter


def speedup(share, factor):
    """How many times faster the whole program becomes. factor can be float('inf')."""
    raise NotImplementedError("your turn")


def self_time(samples):
    """samples: lists of function names, outermost first. {name: share of the samples in which it was the innermost}."""
    raise NotImplementedError("your turn")


def total_time(samples):
    """{name: share of the samples in which it appears anywhere in the stack}. Empty samples do not count."""
    raise NotImplementedError("your turn")


def bottleneck(calculations, moved, per_second, bandwidth):
    """(seconds, "memory" or "calculations"). The two things happen together: the slower decides. Ties: "calculations"."""
    raise NotImplementedError("your turn")


def free_batch(weights, bytes_each, per_second, bandwidth):
    """Largest number of people served in the time needed to read the weights once.

    One word for one person takes 2 * weights calculations. At least 1.
    """
    raise NotImplementedError("your turn")


def gpu_busy(intervals, start, end):
    """Share of the time from start to end covered by at least one (begin, finish). Parts outside do not count."""
    raise NotImplementedError("your turn")
