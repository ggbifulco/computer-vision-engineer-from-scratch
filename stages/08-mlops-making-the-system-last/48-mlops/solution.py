"""A registry that can go back: reference solution"""
import hashlib


def fingerprint(files):
    """files {name: bytes} -> 12 characters. It depends on names and contents, not on the order of the dictionary."""
    h = hashlib.sha256()
    for name in sorted(files):
        for part in (name.encode(), files[name]):
            h.update(len(part).to_bytes(8, "big") + part)
    return h.hexdigest()[:12]


def changes(old, new):
    """{"added": [...], "removed": [...], "modified": [...]}, each a sorted list of names."""
    return {"added": sorted(new.keys() - old.keys()), "removed": sorted(old.keys() - new.keys()),
            "modified": sorted(k for k in old.keys() & new.keys() if old[k] != new[k])}


class Registry:
    """Versions are numbered from 1. history holds the versions put in use, the last one is the champion."""

    def __init__(self):
        self.versions = {}
        self.history = []

    def register(self, files, score):
        """Save the card {"data": fingerprint, "files": sorted names, "score": score} and return the version number."""
        n = len(self.versions) + 1
        self.versions[n] = {"data": fingerprint(files), "files": sorted(files), "score": score}
        return n

    @property
    def champion(self):
        """Version in use, or None."""
        return self.history[-1] if self.history else None

    def promote(self, n, margin=0.01):
        """Put version n in use if there is no champion or if score(n) >= score(champion) + margin (allow 1e-9 of rounding).

        Returns True or False.
        """
        if self.champion and self.versions[n]["score"] < self.versions[self.champion]["score"] + margin - 1e-9:
            return False
        self.history.append(n)
        return True

    def rollback(self):
        """Go back to the version used before and return it. ValueError if there is none."""
        if len(self.history) < 2:
            raise ValueError("no previous version")
        self.history.pop()
        return self.champion

    def affected_by(self, name):
        """Sorted versions trained with the file called name."""
        return [n for n, card in sorted(self.versions.items()) if name in card["files"]]
