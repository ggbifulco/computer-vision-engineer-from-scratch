"""Read a VLM's answers and find out when it makes things up

Instructions in README.md. Check your work with: python learn.py check 40
"""
import re


def parse_boxes(text, width, height, scale=1000):
    """Read "label: [x1, y1, x2, y2]" items from a model's answer, one or more per line, coordinates in 0..scale.

    Return (boxes, rejected): boxes = [(label, (x1, y1, x2, y2) in pixels as floats)] and rejected = number of items with
    coordinates outside 0..scale or with no area (x2 <= x1 or y2 <= y1). Labels are letters, digits, spaces, "_" and "-",
    stripped.
    """
    raise NotImplementedError("your turn")


def yes_no(answer):
    """True / False from the first word "yes" or "no" (any case), None if there is neither."""
    raise NotImplementedError("your turn")


def paired_report(answers):
    """answers: [(answer about a PRESENT object, answer about an ABSENT one)] as text, one pair per image.

    Return {"recall": present answered yes, "hallucination": absent answered yes, "paired": both right}
    as shares of all the pairs. An unreadable answer is never right, and is not a hallucination.
    """
    raise NotImplementedError("your turn")
