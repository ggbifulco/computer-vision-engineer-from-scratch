"""A fair comparison between two methods: reference solution"""
import numpy as np


def mixup(x, t, a, rng):
    """x (n, ...), t (n, classes). One lam from rng.beta(a, a), then one rng.permutation(n). Returns the blended pair."""
    lam, other = rng.beta(a, a), rng.permutation(len(x))
    return lam * x + (1 - lam) * x[other], lam * t + (1 - lam) * t[other]


def paired(a, b, rng, times=4000):
    """Results of two methods, seed by seed. (mean of b - a, low, high) with a 95% bootstrap range."""
    d = np.asarray(b) - np.asarray(a)
    means = d[rng.integers(0, len(d), (times, len(d)))].mean(1)
    return d.mean(), *np.percentile(means, (2.5, 97.5))


def verdict(low, high):
    """ "better" if the whole range is above 0, "worse" if it is below, otherwise "no evidence"."""
    return "better" if low > 0 else "worse" if high < 0 else "no evidence"


def fair_choice(validation, test):
    """Both: {configuration: list of results}. (configuration with the best validation mean, its test mean)."""
    best = max(validation, key=lambda k: np.mean(validation[k]))
    return best, np.mean(test[best])


def lucky_gain(n, spread, rng, trials=20000):
    """Average of (best of n) minus (one attempt), when every attempt is normal with the same mean and this spread."""
    return (rng.normal(0, spread, (trials, n)).max(1) - rng.normal(0, spread, trials)).mean()


def ablation(run, pieces):
    """run(set of active pieces) gives a score. {piece: score of everything - score without it}, largest loss first."""
    full = run(set(pieces))
    drop = {p: full - run(set(pieces) - {p}) for p in pieces}
    return dict(sorted(drop.items(), key=lambda kv: -kv[1]))
