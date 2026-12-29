"""Give every mistake a name: reference solution"""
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
    table = iou([p[0] for p in predictions], [t[0] for t in truths])
    matched, labels = set(), [None] * len(predictions)
    for i in sorted(range(len(predictions)), key=lambda i: -predictions[i][2]):
        same = [j for j, t in enumerate(truths) if t[1] == predictions[i][1]]
        other = [j for j in range(len(truths)) if j not in same]
        free = [j for j in same if j not in matched and table[i, j] >= good]
        if free:
            matched.add(max(free, key=lambda j: table[i, j]))
            labels[i] = "correct"
        elif any(table[i, j] >= good for j in same):
            labels[i] = "duplicate"
        elif any(table[i, j] >= good for j in other):
            labels[i] = "class"
        elif any(table[i, j] >= weak for j in same):
            labels[i] = "location"
        else:
            labels[i] = "background"
    return labels, len(truths) - len(matched)


def false_alarms_per_hour(labels_per_frame, fps):
    """Everything not "correct" counts as a false alarm. labels_per_frame: list of lists of labels."""
    wrong = sum(label != "correct" for frame in labels_per_frame for label in frame)
    return wrong / (len(labels_per_frame) / fps / 3600)
