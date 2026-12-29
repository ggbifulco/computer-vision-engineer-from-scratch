"""Reading a profile and finding the limit: reference solution"""
from collections import Counter


def speedup(share, factor):
    """How many times faster the whole program becomes. factor can be float('inf')."""
    return 1 / (1 - share + share / factor)


def self_time(samples):
    """samples: lists of function names, outermost first. {name: share of the samples in which it was the innermost}."""
    seen = Counter(s[-1] for s in samples if s)
    return {name: n / seen.total() for name, n in seen.items()}


def total_time(samples):
    """{name: share of the samples in which it appears anywhere in the stack}. Empty samples do not count."""
    samples = [s for s in samples if s]
    seen = Counter(name for s in samples for name in set(s))
    return {name: n / len(samples) for name, n in seen.items()}


def bottleneck(calculations, moved, per_second, bandwidth):
    """(seconds, "memory" or "calculations"). The two things happen together: the slower decides. Ties: "calculations"."""
    think, carry = calculations / per_second, moved / bandwidth
    return max(think, carry), "memory" if carry > think else "calculations"


def free_batch(weights, bytes_each, per_second, bandwidth):
    """Largest number of people served in the time needed to read the weights once.

    One word for one person takes 2 * weights calculations. At least 1.
    """
    read = weights * bytes_each / bandwidth
    return max(1, int(read * per_second / (2 * weights) + 1e-9))


def gpu_busy(intervals, start, end):
    """Share of the time from start to end covered by at least one (begin, finish). Parts outside do not count."""
    covered, reached = 0.0, start
    for a, b in sorted(intervals):
        a, b = max(a, reached), min(b, end)
        if b > a:
            covered += b - a
            reached = b
    return covered / (end - start)
