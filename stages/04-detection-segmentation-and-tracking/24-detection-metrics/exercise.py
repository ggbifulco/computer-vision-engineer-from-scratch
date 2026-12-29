"""Give every mistake a name

Instructions in README.md. Check your work with: python learn.py check 24
"""
import numpy as np


def iou(a, b):
    """(n, 4), (m, 4) xyxy -> (n, m)"""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    tl, br = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(-1)
    area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter)


def diagnose(predictions, truths, good=0.5, weak=0.1):
    """predictions: [(box, class, score)], truths: [(box, class)], one image.

    Visit predictions by decreasing score and give each the first label that applies:
      "correct"     IoU >= good with a truth of the same class not matched yet (take the highest IoU, and match it)
      "duplicate"   IoU >= good with a truth of the same class already matched
      "class"       IoU >= good with a truth of another class
      "location"    weak <= IoU < good with a truth of the same class
      "background"  anything else
    Return (labels in the original order of predictions, number of truths never matched).
    """
    raise NotImplementedError("your turn")


def false_alarms_per_hour(labels_per_frame, fps):
    """Everything not "correct" counts as a false alarm. labels_per_frame: list of lists of labels."""
    raise NotImplementedError("your turn")
