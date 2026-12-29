"""Cache, secrets and a gate before release

Instructions in README.md. Check your work with: python learn.py check 44
"""
import hashlib


def fingerprint(*parts):
    """Given. A short code that changes if any part changes."""
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:8]


def build(recipe, files, cache):
    """Seconds spent building. A layer is free if its line, its files and all the layers before are the same.

    recipe: list of (line, files_needed, seconds). cache: a set of fingerprints, to update.
    """
    raise NotImplementedError("your turn")


def leaked(layers, secrets):
    """Names of the secret files that can still be recovered from the image, sorted.

    layers: list of {file: content}, where content None means "deleted here".
    """
    raise NotImplementedError("your turn")


def gate(old, new, critical, margin):
    """Can the new version go out? Returns (True or False, reason).

    old, new: {case: True if right}. No critical case that worked may break ("critical"),
    and the share of right answers may not drop by more than `margin` ("worse"). Otherwise "ok".
    Cases missing from `new` count as wrong.
    """
    raise NotImplementedError("your turn")


def gets_new_version(user, share):
    """True for about `share` users out of 100. The same user always gets the same answer.

    When `share` grows, whoever already had the new version must keep it.
    """
    raise NotImplementedError("your turn")
