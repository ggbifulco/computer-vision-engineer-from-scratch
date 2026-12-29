from helpers import load

ex = load(__file__)

import numpy as np
import pytest

VOCAB = {"a photo of a cat": [10, 0, 0], "a drawing of a cat": [1, 1, 0], "a photo of a dog": [0, 0, 3], "a drawing of a dog": [0, 1, 1]}
embed = lambda texts: np.array([VOCAB[t] for t in texts], float)
NAMES, TEMPLATES = ["cat", "dog"], ["a photo of a {}", "a drawing of a {}"]


def test_every_template_has_the_same_weight():
    v = ex.class_vectors(embed, NAMES, TEMPLATES)
    assert np.allclose(np.linalg.norm(v, axis=1), 1)
    a, b = np.array([1, 0, 0]), np.array([1, 1, 0]) / 2 ** .5
    assert np.allclose(v[0], (a + b) / np.linalg.norm(a + b))


def test_rejection():
    v = ex.class_vectors(embed, NAMES, TEMPLATES)
    photos = np.array([[5, 1, 0], [0, 0.1, 0.4], [-1, 0.2, -1]])
    assert ex.classify(photos, v, NAMES, 0.5) == ["cat", "dog", None]


def test_choose_minimum():
    assert ex.choose_minimum([.30, .32, .28], [.10, .20]) == .28
    assert ex.choose_minimum([.30, .32, .15], [.10, .20, .21]) == .30


def test_recall():
    rng = np.random.default_rng(0)
    img = rng.normal(size=(50, 16))
    assert ex.recall_at_k(img * 3, img, 1) == 1
    shuffled = np.roll(img, 1, axis=0)
    assert ex.recall_at_k(shuffled, img, 1) == 0
    assert ex.recall_at_k(shuffled, img, 50) == 1
