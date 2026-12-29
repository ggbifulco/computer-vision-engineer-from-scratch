"""Clean a mask and measure an object

Instructions in README.md. Check your work with: python learn.py check 4
"""
import numpy as np


def erode(mask, r=1):
    """A pixel survives only if the whole (2r+1) x (2r+1) square around it is True. Outside the image counts as False."""
    raise NotImplementedError("your turn")


def dilate(mask, r=1):
    """A pixel becomes True if any pixel in the square around it is True."""
    raise NotImplementedError("your turn")


def opening(mask, r=1):
    """Removes specks smaller than the square, keeps the size of the rest"""
    raise NotImplementedError("your turn")


def closing(mask, r=1):
    """Fills small holes and gaps. Pad by r before working, so objects touching the border are not eaten."""
    raise NotImplementedError("your turn")


def measure(mask):
    """Describe a mask containing one object: {"area", "box": (x1, y1, x2, y2) with x2, y2 exclusive,
    "centre": (x, y) mean of the pixel coordinates, "fill": area / box area}. None if the mask is empty."""
    raise NotImplementedError("your turn")
