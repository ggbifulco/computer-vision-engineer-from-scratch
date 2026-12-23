"""Data augmentation that reflects reality

Geometric and photometric transforms, with labels that follow them.
https://futureintelligence.space/academy/paths/computer-vision-engineer/image-augmentation
"""
import numpy as np
rng = np.random.default_rng(0)

def hflip(img, boxes, p=0.5):                               # boxes: x1, y1, x2, y2
    if rng.random() > p: return img, boxes
    w = img.shape[1]; b = boxes.copy()
    b[:, [0, 2]] = w - boxes[:, [2, 0]]                     # swap: the left edge becomes the right one
    return img[:, ::-1], b

def random_crop(img, boxes, scale=(0.6, 1.0), min_visible=0.3):
    h, w = img.shape[:2]; s = rng.uniform(*scale)
    ch, cw = int(h * s), int(w * s)
    y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    b = boxes - [x0, y0, x0, y0]
    clipped = np.clip(b, 0, [cw, ch, cw, ch])
    area = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
    keep = area(clipped) / area(boxes) >= min_visible       # a sliver of an object is not an example
    return img[y0:y0 + ch, x0:x0 + cw], clipped[keep]

def photometric(img, boxes, strength=0.3):
    gain, bias = 1 + rng.uniform(-strength, strength), rng.uniform(-strength, strength) * 80
    noisy = img.astype(np.float32) * gain + bias + rng.normal(0, 6, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8), boxes   # clip BEFORE going back to uint8

def compose(*fs):
    def run(img, boxes):
        for f in fs: img, boxes = f(img, boxes)
        return img, boxes
    return run

def scene():
    img = np.full((100, 150, 3), 60, np.uint8); box = np.array([[20, 30, 60, 55]])
    img[30:55, 20:60] = 200
    return img, box

def alignment(img, boxes):                                  # is the object really inside its box?
    bright = img.mean(-1) > 110; x1, y1, x2, y2 = boxes[0].astype(int)
    return bright[y1:y2, x1:x2].mean()

aug = compose(hflip, random_crop, photometric)
scores, lost = [], 0
for _ in range(300):
    img, boxes = aug(*scene())
    if len(boxes) == 0: lost += 1
    else: scores.append(alignment(img, boxes))
print(f"object fills its box: {np.mean(scores):.1%} on average, minimum {min(scores):.1%}; dropped {lost} of 300")

img, box = scene()                                          # the classic bug: flip pixels, forget the box
print(f"flipped image with the old box: {alignment(img[:, ::-1], box):.1%}")
