"""Find the photos that are almost the same: reference solution"""
import numpy as np


def dhash(gray, size=8):
    """Difference hash of a grey image (H, W): boolean vector of size * size bits.

    Shrink to (size, size + 1) by averaging blocks (row edges np.linspace(0, H, size + 1).astype(int), columns likewise with
    size + 2), then compare each cell with the one on its right: bit = right > left. Images are at least 16 x 16.
    """
    h, w = gray.shape
    rows, cols = np.linspace(0, h, size + 1).astype(int), np.linspace(0, w, size + 2).astype(int)
    small = np.array([[gray[rows[i]:rows[i + 1], cols[j]:cols[j + 1]].mean() for j in range(size + 1)] for i in range(size)])
    return (small[:, 1:] > small[:, :-1]).ravel()


def groups(hashes, max_bits=6):
    """Group number for each image. Two images are linked if their hashes differ in at most max_bits bits, and links
    chain: if a~b and b~c, all three share the group. Number the groups by first appearance: 0, 1, 2..."""
    hashes = np.asarray(hashes, bool)
    label = [None] * len(hashes)
    count = 0
    for i in range(len(hashes)):
        if label[i] is not None:
            continue
        label[i], stack = count, [i]
        while stack:
            near = np.flatnonzero((hashes != hashes[stack.pop()]).sum(1) <= max_bits)
            for j in near:
                if label[j] is None:
                    label[j] = count
                    stack.append(int(j))
        count += 1
    return label


def leaks(train_hashes, test_hashes, max_bits=6):
    """Indices of the test images that have a near-duplicate in training."""
    train = np.asarray(train_hashes, bool)
    return [i for i, h in enumerate(test_hashes) if (train != h).sum(1).min() <= max_bits]
