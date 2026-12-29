"""From windows to events: reference solution"""
def windows(frames, length, step):
    """First frame of each window. The last window ends exactly at the end of the video. If frames <= length: [0]."""
    if frames <= length:
        return [0]
    out = list(range(0, frames - length + 1, step))
    return out if out[-1] == frames - length else out + [frames - length]


def events(starts, scores, length, limit=0.6, least=1):
    """Windows with score > limit that touch or overlap become one (start, end). Events with < least windows are dropped."""
    out = []
    for s, p in zip(starts, scores):
        if p <= limit:
            continue
        if out and s <= out[-1][1]:
            out[-1][1], out[-1][2] = s + length, out[-1][2] + 1
        else:
            out.append([s, s + length, 1])
    return [(a, b) for a, b, n in out if n >= least]


def iou(a, b):
    """Intersection over union of two (start, end) intervals."""
    both = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return both / (a[1] - a[0] + b[1] - b[0] - both)


def score_events(predicted, true, limit=0.5):
    """(found, false alarms, missed). In order, each prediction takes the free true event with the highest IoU, if >= limit."""
    free, found = list(true), 0
    for p in predicted:
        best = max(free, key=lambda t: iou(p, t), default=None)
        if best is not None and iou(p, best) >= limit:
            free.remove(best)
            found += 1
    return found, len(predicted) - found, len(free)
