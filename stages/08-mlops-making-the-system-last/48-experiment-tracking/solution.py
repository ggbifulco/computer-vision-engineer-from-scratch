"""Is B really better than A?: reference solution"""
from itertools import product

import numpy as np


def sign_flip_p(differences):
    """Exact two-sided p-value of a mean difference: the share of all 2ⁿ sign assignments whose |mean|
    is at least the observed one (allow 1e-12 of tolerance)."""
    d = np.asarray(differences, float)
    signs = np.array(list(product([1, -1], repeat=len(d))))
    means = np.abs((signs * d).mean(1))
    return float((means >= abs(d.mean()) - 1e-12).mean())


def compare(a, b, alpha=0.05):
    """a, b: dict split -> score (higher is better). Use only the splits both have; at least 2, else ValueError.

    Return {"splits", "delta": mean(b - a), "p", "verdict"}: "better", "worse" or "indistinguishable".
    """
    shared = sorted(a.keys() & b.keys())
    if len(shared) < 2:
        raise ValueError("need at least two shared splits")
    d = np.array([b[s] - a[s] for s in shared])
    p = sign_flip_p(d)
    verdict = "indistinguishable" if p > alpha else "better" if d.mean() > 0 else "worse"
    return {"splits": len(shared), "delta": float(d.mean()), "p": p, "verdict": verdict}


def flatten(params, prefix=""):
    """{"model": {"depth": 3}, "lr": 0.1} -> {"model.depth": 3, "lr": 0.1}, for searchable logs.
    Empty dicts are kept as values."""
    out = {}
    for k, v in params.items():
        if isinstance(v, dict) and v:
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[prefix + str(k)] = v
    return out
