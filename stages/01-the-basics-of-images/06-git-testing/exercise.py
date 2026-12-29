"""A small Git that finds the culprit

Instructions in README.md. Check your work with: python learn.py check 6
"""
import hashlib


def blob_id(content):
    """content (bytes) -> the 40 characters that `git hash-object` prints."""
    raise NotImplementedError("your turn")


class Repo:
    """commits: {name: {"files": {file: content}, "message": str, "parent": name or None}}. head: name of the last commit."""

    def __init__(self):
        self.commits = {}
        self.head = None

    def commit(self, files, message):
        """Save a snapshot of files {name: bytes}, move head and return the name of the commit (40 characters)."""
        raise NotImplementedError("your turn")

    def log(self):
        """Messages from the most recent commit back to the first."""
        raise NotImplementedError("your turn")


def merge3(base, ours, theirs):
    """Three dictionaries {name: bytes} -> (merged files, sorted names in conflict). Files in conflict are left out of the first."""
    raise NotImplementedError("your turn")


def first_bad(commits, works):
    """The first commit for which works(commit) is False. The first of the list works, the last does not, and once broken it stays broken."""
    raise NotImplementedError("your turn")
