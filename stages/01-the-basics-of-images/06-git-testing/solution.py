"""A small Git that finds the culprit: reference solution"""
import hashlib


def blob_id(content):
    """content (bytes) -> the 40 characters that `git hash-object` prints."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


class Repo:
    """commits: {name: {"files": {file: content}, "message": str, "parent": name or None}}. head: name of the last commit."""

    def __init__(self):
        self.commits = {}
        self.head = None

    def commit(self, files, message):
        """Save a snapshot of files {name: bytes}, move head and return the name of the commit (40 characters)."""
        h = hashlib.sha1(f"{self.head}\0{message}\0".encode())
        for name in sorted(files):
            h.update(f"{name}\0{blob_id(files[name])}\0".encode())
        self.commits[h.hexdigest()] = {"files": dict(files), "message": message, "parent": self.head}
        self.head = h.hexdigest()
        return self.head

    def log(self):
        """Messages from the most recent commit back to the first."""
        out, at = [], self.head
        while at:
            out.append(self.commits[at]["message"])
            at = self.commits[at]["parent"]
        return out


def merge3(base, ours, theirs):
    """Three dictionaries {name: bytes} -> (merged files, sorted names in conflict). Files in conflict are left out of the first."""
    merged, conflicts = {}, []
    for name in sorted(base.keys() | ours.keys() | theirs.keys()):
        b, o, t = base.get(name), ours.get(name), theirs.get(name)
        if o == t or t == b:
            result = o
        elif o == b:
            result = t
        else:
            conflicts.append(name)
            continue
        if result is not None:
            merged[name] = result
    return merged, conflicts


def first_bad(commits, works):
    """The first commit for which works(commit) is False. The first of the list works, the last does not, and once broken it stays broken."""
    low, high = 0, len(commits) - 1
    while high - low > 1:
        middle = (low + high) // 2
        if works(commits[middle]):
            low = middle
        else:
            high = middle
    return commits[high]
