"""Boxes without format mix-ups: reference solution"""
import numpy as np


def convert(boxes, source, target, size=None):
    """Convert boxes (n, 4) between "xyxy", "xywh" (top-left + sides) and "cxcywhn" (centre + sides, divided by
    the image size). size = (width, height) is needed for "cxcywhn": raise ValueError if missing."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    if "cxcywhn" in (source, target) and size is None:
        raise ValueError("normalised boxes need the image size")
    if source == "xywh":
        b = np.c_[b[:, :2], b[:, :2] + b[:, 2:]]
    elif source == "cxcywhn":
        c, s = b[:, :2] * size, b[:, 2:] * size
        b = np.c_[c - s / 2, c + s / 2]
    if target == "xywh":
        return np.c_[b[:, :2], b[:, 2:] - b[:, :2]]
    if target == "cxcywhn":
        return np.c_[(b[:, :2] + b[:, 2:]) / 2 / size, (b[:, 2:] - b[:, :2]) / size]
    return b


def giou(a, b):
    """Generalised IoU for matching rows of a and b (n, 4) xyxy: IoU - (hull - union) / hull,
    where hull is the area of the smallest box containing both."""
    area = lambda lo, hi: np.clip(hi - lo, 0, None).prod(1)
    inter = area(np.maximum(a[:, :2], b[:, :2]), np.minimum(a[:, 2:], b[:, 2:]))
    union = area(a[:, :2], a[:, 2:]) + area(b[:, :2], b[:, 2:]) - inter
    hull = area(np.minimum(a[:, :2], b[:, :2]), np.maximum(a[:, 2:], b[:, 2:]))
    return inter / union - (hull - union) / hull


def nms(boxes, scores, classes, threshold):
    """Indices kept, by decreasing score. A box is dropped if its IoU with a kept box OF THE SAME CLASS is > threshold."""
    order, keep = list(np.argsort(-np.asarray(scores), kind="stable")), []
    area = lambda q: (q[2] - q[0]) * (q[3] - q[1])
    for i in order:
        clear = True
        for j in keep:
            if classes[i] != classes[j]:
                continue
            a, b = boxes[i], boxes[j]
            inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            if inter / (area(a) + area(b) - inter) > threshold:
                clear = False
                break
        if clear:
            keep.append(int(i))
    return keep
