"""A fair comparison between two methods

Instructions in README.md. Check your work with: python learn.py check 54
"""
import numpy as np


def mixup(x, t, a, rng):
    """x (n, ...), t (n, classes). One lam from rng.beta(a, a), then one rng.permutation(n). Returns the blended pair."""
    raise NotImplementedError("your turn")


def paired(a, b, rng, times=4000):
    """Results of two methods, seed by seed. (mean of b - a, low, high) with a 95% bootstrap range."""
    raise NotImplementedError("your turn")


def verdict(low, high):
    """ "better" if the whole range is above 0, "worse" if it is below, otherwise "no evidence"."""
    raise NotImplementedError("your turn")


def fair_choice(validation, test):
    """Both: {configuration: list of results}. (configuration with the best validation mean, its test mean)."""
    raise NotImplementedError("your turn")


def lucky_gain(n, spread, rng, trials=20000):
    """Average of (best of n) minus (one attempt), when every attempt is normal with the same mean and this spread."""
    raise NotImplementedError("your turn")


def ablation(run, pieces):
    """run(set of active pieces) gives a score. {piece: score of everything - score without it}, largest loss first."""
    raise NotImplementedError("your turn")
