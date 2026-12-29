"""Rotate the boxes and mix two photos

Instructions in README.md. Check your work with: python learn.py check 18
"""
import numpy as np


def rotate90(img, boxes, times):
    """Rotate counter-clockwise by 90 degrees `times` times (as np.rot90), boxes (n, 4) x1, y1, x2, y2 included."""
    raise NotImplementedError("your turn")


def rotate_boxes(boxes, degrees, centre):
    """Axis-aligned boxes that enclose the originals after rotating them by `degrees` around `centre` (x, y).

    Rotation of a point: x' = cx + dx cos + dy sin,  y' = cy - dx sin + dy cos (counter-clockwise on screen).
    """
    raise NotImplementedError("your turn")


def cutmix(img_a, label_a, img_b, label_b, share, centre):
    """Paste a rectangle of img_b (same position) on a copy of img_a. Labels are one-hot float vectors.

    The rectangle has sides int(H * sqrt(share)) and int(W * sqrt(share)), top-left corner at centre - side // 2,
    clipped to the image. Mix the labels by the area REALLY pasted. centre is (row, column).
    """
    raise NotImplementedError("your turn")
