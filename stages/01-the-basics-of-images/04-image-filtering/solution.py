"""Clean a mask and measure an object: reference solution"""
import numpy as np


def erode(mask, r=1):
    """A pixel survives only if the whole (2r+1) x (2r+1) square around it is True. Outside the image counts as False."""
    p = np.pad(np.asarray(mask, bool), r)
    return np.lib.stride_tricks.sliding_window_view(p, (2 * r + 1,) * 2).all((2, 3))


def dilate(mask, r=1):
    """A pixel becomes True if any pixel in the square around it is True."""
    p = np.pad(np.asarray(mask, bool), r)
    return np.lib.stride_tricks.sliding_window_view(p, (2 * r + 1,) * 2).any((2, 3))


def opening(mask, r=1):
    """Removes specks smaller than the square, keeps the size of the rest"""
    return dilate(erode(mask, r), r)


def closing(mask, r=1):
    """Fills small holes and gaps. Pad by r before working, so objects touching the border are not eaten."""
    p = np.pad(np.asarray(mask, bool), r)
    return erode(dilate(p, r), r)[r:-r, r:-r]


def measure(mask):
    """Describe a mask containing one object: {"area", "box": (x1, y1, x2, y2) with x2, y2 exclusive,
    "centre": (x, y) mean of the pixel coordinates, "fill": area / box area}. None if the mask is empty."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return {"area": len(ys), "box": box, "centre": (float(xs.mean()), float(ys.mean())),
            "fill": len(ys) / ((box[2] - box[0]) * (box[3] - box[1]))}
