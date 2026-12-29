"""From windows to events

Instructions in README.md. Check your work with: python learn.py check 30
"""
def windows(frames, length, step):
    """First frame of each window. The last window ends exactly at the end of the video. If frames <= length: [0]."""
    raise NotImplementedError("your turn")


def events(starts, scores, length, limit=0.6, least=1):
    """Windows with score > limit that touch or overlap become one (start, end). Events with < least windows are dropped."""
    raise NotImplementedError("your turn")


def iou(a, b):
    """Intersection over union of two (start, end) intervals."""
    raise NotImplementedError("your turn")


def score_events(predicted, true, limit=0.5):
    """(found, false alarms, missed). In order, each prediction takes the free true event with the highest IoU, if >= limit."""
    raise NotImplementedError("your turn")
