"""A classifier made of words that can say "none of these": reference solution"""
import numpy as np


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def class_vectors(embed, names, templates):
    """One unit vector per class: embed every template.format(name), normalise each, average, normalise again.
    embed: list of str -> (n, d)"""
    return np.stack([unit(unit(embed([t.format(name) for t in templates])).mean(0)) for name in names])


def classify(images, classes, names, minimum):
    """Name of the most similar class for each image vector (n, d), or None if the best cosine is below minimum."""
    sims = unit(images) @ classes.T
    return [names[i] if s >= minimum else None for i, s in zip(sims.argmax(1), sims.max(1))]


def choose_minimum(known, unknown):
    """Threshold maximising (known kept + unknown rejected) / all, given the best cosines of images that do / don't belong to
    any class. Kept means >= threshold. Candidates: all the values in known; on ties take the lowest."""
    known, unknown = np.asarray(known), np.asarray(unknown)
    return float(max(sorted(set(known.tolist())), key=lambda t: (known >= t).sum() + (unknown < t).sum()))


def recall_at_k(texts, images, k):
    """Share of texts whose own image (same row) is among the k most similar. Vectors are not normalised."""
    sims = unit(texts) @ unit(images).T
    better = (sims > np.diag(sims)[:, None]).sum(1)
    return float((better < k).mean())
