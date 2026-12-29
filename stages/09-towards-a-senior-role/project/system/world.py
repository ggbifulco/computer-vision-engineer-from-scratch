"""The outside world: a jam line, its camera, its archive of labelled photos and its slow disk.

Do not change this file. Photos are 240 x 320. The camera gives the colours in the order blue, green, red.
In the top left corner of every photo there is a white card, 16 x 16, always in the same place.
"""
import time

import numpy as np

JAMS = {"strawberry": (60, 50, 170), "apricot": (60, 130, 200), "blueberry": (110, 60, 80)}  # blue, green, red
DEADLINE = 0.25  # seconds between the photo and the moment the jar reaches the ejector


def photo(rng, cracked, light=1.0, faintest=16):
    """One jar, somewhere in the photo. A crack reflects a bluish light"""
    image = np.full((240, 320, 3), 25.0)
    top, left = rng.integers(20, 90), rng.integers(30, 200)
    image[top:top + 130, left:left + 90] = list(JAMS.values())[rng.integers(3)]
    for r in range(top + 45, top + 85, 8):  # the label: lines of red text
        image[r:r + 2, left + 12:left + 78, 1:] += (30, 80)
    if cracked:
        a, length = rng.uniform(0, np.pi), rng.uniform(25, 45)
        r0, c0 = top + rng.uniform(35, 95), left + rng.uniform(16, 74)
        s = np.linspace(-length / 2, length / 2, 120)
        r, c = np.round(r0 + s * np.sin(a)).astype(int), np.round(c0 + s * np.cos(a)).astype(int)
        inside = (r > top + 8) & (r < top + 122) & (c > left + 8) & (c < left + 82)
        image[r[inside], c[inside]] += np.array([1, 0.2, 0.1]) * (faintest + rng.exponential(35))
    image[:16, :16] = 230
    return np.clip(image * light + rng.normal(0, 4, image.shape), 0, 255).astype(np.uint8)


def archive(n=400, seed=1):
    """(photos, cracked). Labelled last month from files saved by an ordinary program: red, green, blue"""
    rng = np.random.default_rng(seed)
    cracked = rng.random(n) < 0.5
    return [photo(rng, c)[..., ::-1] for c in cracked], cracked


def save(image):
    """The disk where rejected photos are kept, for the training of the next model"""
    time.sleep(0.15)
