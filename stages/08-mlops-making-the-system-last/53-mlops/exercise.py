"""A registry that can go back

Instructions in README.md. Check your work with: python learn.py check 53
"""
import hashlib


def fingerprint(files):
    """files {name: bytes} -> 12 characters. It depends on names and contents, not on the order of the dictionary."""
    raise NotImplementedError("your turn")


def changes(old, new):
    """{"added": [...], "removed": [...], "modified": [...]}, each a sorted list of names."""
    raise NotImplementedError("your turn")


class Registry:
    """Versions are numbered from 1. history holds the versions put in use, the last one is the champion."""

    def __init__(self):
        self.versions = {}
        self.history = []

    def register(self, files, score):
        """Save the card {"data": fingerprint, "files": sorted names, "score": score} and return the version number."""
        raise NotImplementedError("your turn")

    @property
    def champion(self):
        """Version in use, or None."""
        raise NotImplementedError("your turn")

    def promote(self, n, margin=0.01):
        """Put version n in use if there is no champion or if score(n) >= score(champion) + margin (allow 1e-9 of rounding).

        Returns True or False.
        """
        raise NotImplementedError("your turn")

    def rollback(self):
        """Go back to the version used before and return it. ValueError if there is none."""
        raise NotImplementedError("your turn")

    def affected_by(self, name):
        """Sorted versions trained with the file called name."""
        raise NotImplementedError("your turn")
