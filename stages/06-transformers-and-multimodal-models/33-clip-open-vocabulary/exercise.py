"""A classifier made of words that can say "none of these"

Instructions in README.md. Check your work with: python learn.py check 33
"""
import numpy as np


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def class_vectors(embed, names, templates):
    """One unit vector per class: embed every template.format(name), normalise each, average, normalise again.
    embed: list of str -> (n, d)"""
    raise NotImplementedError("your turn")


def classify(images, classes, names, minimum):
    """Name of the most similar class for each image vector (n, d), or None if the best cosine is below minimum."""
    raise NotImplementedError("your turn")


def choose_minimum(known, unknown):
    """Threshold maximising (known kept + unknown rejected) / all, given the best cosines of images that do / don't belong to
    any class. Kept means >= threshold. Candidates: all the values in known; on ties take the lowest."""
    raise NotImplementedError("your turn")


def recall_at_k(texts, images, k):
    """Share of texts whose own image (same row) is among the k most similar. Vectors are not normalised."""
    raise NotImplementedError("your turn")
