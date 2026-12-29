"""Boxes without format mix-ups

Instructions in README.md. Check your work with: python learn.py check 24
"""
import numpy as np


def convert(boxes, source, target, size=None):
    """Convert boxes (n, 4) between "xyxy", "xywh" (top-left + sides) and "cxcywhn" (centre + sides, divided by
    the image size). size = (width, height) is needed for "cxcywhn": raise ValueError if missing."""
    raise NotImplementedError("your turn")


def giou(a, b):
    """Generalised IoU for matching rows of a and b (n, 4) xyxy: IoU - (hull - union) / hull,
    where hull is the area of the smallest box containing both."""
    raise NotImplementedError("your turn")


def nms(boxes, scores, classes, threshold):
    """Indices kept, by decreasing score. A box is dropped if its IoU with a kept box OF THE SAME CLASS is > threshold."""
    raise NotImplementedError("your turn")
