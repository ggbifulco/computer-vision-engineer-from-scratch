"""Run only what changed

Instructions in README.md. Check your work with: python learn.py check 47
"""
import hashlib
import inspect
import json
import pickle
from pathlib import Path


def fingerprint(fn, params, upstream):
    """Hex digest that changes when the source of fn, its params (dict, order irrelevant) or the
    upstream digests (list, order relevant) change."""
    raise NotImplementedError("your turn")


class Pipeline:
    def __init__(self, store):
        self.store, self.steps, self.executed = Path(store), {}, []
        self.store.mkdir(parents=True, exist_ok=True)

    def add(self, name, fn, needs=(), **params):
        self.steps[name] = (fn, tuple(needs), params)

    def run(self, target):
        """Return the result of `target`, called as fn(*results of needs, **params).

        A step whose fingerprint is already in the store is loaded, not executed; upstream results are
        loaded only if needed. Append the name of each executed step to self.executed.
        Raise ValueError on a circular dependency. A step that fails must leave nothing behind:
        write to a temporary file and rename it.
        """
        raise NotImplementedError("your turn")

    # Add the helper methods you need below this line
