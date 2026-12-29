"""Find the photos that are almost the same

Instructions in README.md. Check your work with: python learn.py check 22
"""
import numpy as np


def dhash(gray, size=8):
    """Difference hash of a grey image (H, W): boolean vector of size * size bits.

    Shrink to (size, size + 1) by averaging blocks (row edges np.linspace(0, H, size + 1).astype(int), columns likewise with
    size + 2), then compare each cell with the one on its right: bit = right > left. Images are at least 16 x 16.
    """
    raise NotImplementedError("your turn")


def groups(hashes, max_bits=6):
    """Group number for each image. Two images are linked if their hashes differ in at most max_bits bits, and links
    chain: if a~b and b~c, all three share the group. Number the groups by first appearance: 0, 1, 2..."""
    raise NotImplementedError("your turn")


def leaks(train_hashes, test_hashes, max_bits=6):
    """Indices of the test images that have a near-duplicate in training."""
    raise NotImplementedError("your turn")
