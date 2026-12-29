"""Rotate the boxes and mix two photos: reference solution"""
import numpy as np


def rotate90(img, boxes, times):
    """Rotate counter-clockwise by 90 degrees `times` times (as np.rot90), boxes (n, 4) x1, y1, x2, y2 included."""
    boxes = np.asarray(boxes, float)
    for _ in range(times % 4):
        w = img.shape[1]
        img = np.rot90(img)
        x1, y1, x2, y2 = boxes.T
        boxes = np.stack([y1, w - x2, y2, w - x1], 1)
    return img, boxes


def rotate_boxes(boxes, degrees, centre):
    """Axis-aligned boxes that enclose the originals after rotating them by `degrees` around `centre` (x, y).

    Rotation of a point: x' = cx + dx cos + dy sin,  y' = cy - dx sin + dy cos (counter-clockwise on screen).
    """
    x1, y1, x2, y2 = np.asarray(boxes, float).T
    corners = np.stack([np.stack([x1, y1], 1), np.stack([x2, y1], 1), np.stack([x2, y2], 1), np.stack([x1, y2], 1)], 1)
    a = np.deg2rad(degrees)
    d = corners - centre
    x = centre[0] + d[..., 0] * np.cos(a) + d[..., 1] * np.sin(a)
    y = centre[1] - d[..., 0] * np.sin(a) + d[..., 1] * np.cos(a)
    return np.stack([x.min(1), y.min(1), x.max(1), y.max(1)], 1)


def cutmix(img_a, label_a, img_b, label_b, share, centre):
    """Paste a rectangle of img_b (same position) on a copy of img_a. Labels are one-hot float vectors.

    The rectangle has sides int(H * sqrt(share)) and int(W * sqrt(share)), top-left corner at centre - side // 2,
    clipped to the image. Mix the labels by the area REALLY pasted. centre is (row, column).
    """
    h, w = img_a.shape[:2]
    rh, rw = int(h * share ** 0.5), int(w * share ** 0.5)
    top, left = centre[0] - rh // 2, centre[1] - rw // 2
    y0, y1 = max(0, top), min(h, top + rh)
    x0, x1 = max(0, left), min(w, left + rw)
    out = img_a.copy()
    out[y0:y1, x0:x1] = img_b[y0:y1, x0:x1]
    pasted = (y1 - y0) * (x1 - x0) / (h * w)
    return out, (1 - pasted) * np.asarray(label_a) + pasted * np.asarray(label_b)
