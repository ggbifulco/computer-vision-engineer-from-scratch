"""Read a VLM's answers and find out when it makes things up: reference solution"""
import re


def parse_boxes(text, width, height, scale=1000):
    """Read "label: [x1, y1, x2, y2]" items from a model's answer, one or more per line, coordinates in 0..scale.

    Return (boxes, rejected): boxes = [(label, (x1, y1, x2, y2) in pixels as floats)] and rejected = number of items with
    coordinates outside 0..scale or with no area (x2 <= x1 or y2 <= y1). Labels are letters, digits, spaces, "_" and "-",
    stripped.
    """
    boxes, rejected = [], 0
    number = r"\s*(-?\d+(?:\.\d+)?)\s*"
    for m in re.finditer(r"([\w -]+):\s*\[" + ",".join([number] * 4) + r"\]", text):
        x1, y1, x2, y2 = (float(v) for v in m.groups()[1:])
        if not all(0 <= v <= scale for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
            rejected += 1
            continue
        boxes.append((m[1].strip(" -"), (x1 * width / scale, y1 * height / scale, x2 * width / scale, y2 * height / scale)))
    return boxes, rejected


def yes_no(answer):
    """True / False from the first word "yes" or "no" (any case), None if there is neither."""
    m = re.search(r"\b(yes|no)\b", answer.lower())
    return None if m is None else m[1] == "yes"


def paired_report(answers):
    """answers: [(answer about a PRESENT object, answer about an ABSENT one)] as text, one pair per image.

    Return {"recall": present answered yes, "hallucination": absent answered yes, "paired": both right}
    as shares of all the pairs. An unreadable answer is never right, and is not a hallucination.
    """
    parsed = [(yes_no(p), yes_no(a)) for p, a in answers]
    share = lambda test: sum(test(p, a) for p, a in parsed) / len(parsed)
    return {"recall": share(lambda p, a: p is True), "hallucination": share(lambda p, a: a is True),
            "paired": share(lambda p, a: p is True and a is False)}
