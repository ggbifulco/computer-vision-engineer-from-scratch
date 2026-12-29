"""Cache, secrets and a gate before release: reference solution"""
import hashlib


def fingerprint(*parts):
    """Given. A short code that changes if any part changes."""
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:8]


def build(recipe, files, cache):
    """Seconds spent building. A layer is free if its line, its files and all the layers before are the same.

    recipe: list of (line, files_needed, seconds). cache: a set of fingerprints, to update.
    """
    parent, seconds = "", 0
    for line, needs, cost in recipe:
        name = fingerprint(parent, line, {f: files[f] for f in needs})
        if name not in cache:
            cache.add(name)
            seconds += cost
        parent = name
    return seconds


def leaked(layers, secrets):
    """Names of the secret files that can still be recovered from the image, sorted.

    layers: list of {file: content}, where content None means "deleted here".
    """
    return sorted({name for layer in layers for name, content in layer.items()
                   if name in secrets and content is not None})


def gate(old, new, critical, margin):
    """Can the new version go out? Returns (True or False, reason).

    old, new: {case: True if right}. No critical case that worked may break ("critical"),
    and the share of right answers may not drop by more than `margin` ("worse"). Otherwise "ok".
    Cases missing from `new` count as wrong.
    """
    if any(old[c] and not new.get(c, False) for c in critical if c in old):
        return False, "critical"
    before = sum(old.values()) / len(old)
    after = sum(bool(new.get(c, False)) for c in old) / len(old)
    if before - after > margin + 1e-12:
        return False, "worse"
    return True, "ok"


def gets_new_version(user, share):
    """True for about `share` users out of 100. The same user always gets the same answer.

    When `share` grows, whoever already had the new version must keep it.
    """
    return int(fingerprint("release", user), 16) % 100 < share
