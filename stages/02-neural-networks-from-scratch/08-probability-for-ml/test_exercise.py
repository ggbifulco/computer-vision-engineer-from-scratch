from helpers import load

ex = load(__file__)

import math
import pytest

TEXTS = ["win a free prize now", "free money win win", "meeting at noon", "lunch at noon tomorrow", "project meeting tomorrow"]
LABELS = ["spam", "spam", "ham", "ham", "ham"]


@pytest.fixture
def model():
    return ex.NaiveBayes().fit(TEXTS, LABELS)


def test_smoothed_word_probability(model):
    # spam has 9 words, 3 of them "win"; the vocabulary has 12 distinct words
    assert model.log_word("win", "spam") == pytest.approx(math.log((3 + 1) / (9 + 12)))


def test_classifies_and_sums_to_one(model):
    p = model.predict_proba("Free prize")
    assert p["spam"] > 0.8
    assert sum(p.values()) == pytest.approx(1)


def test_unknown_words_leave_the_prior(model):
    assert model.predict_proba("xyzzy plugh") == pytest.approx({"spam": 0.4, "ham": 0.6})


def test_long_message_does_not_underflow(model):
    p = model.predict_proba("win free " * 5000)
    assert p["spam"] == pytest.approx(1)
    assert not math.isnan(p["ham"])
