from helpers import load

ex = load(__file__)

import numpy as np

rng = np.random.default_rng(0)


def picture(seed):
    coarse = np.random.default_rng(seed).uniform(0, 255, (8, 9))
    return np.kron(coarse, np.ones((12, 12)))


def test_by_hand():
    ramp = np.tile(np.arange(90.0), (80, 1))
    assert ex.dhash(ramp).all() and ex.dhash(ramp).shape == (64,)
    assert not ex.dhash(ramp[:, ::-1]).any()


def test_survives_light_noise_and_size():
    a = picture(1)
    for b in (a * 0.7 + 20, a + rng.normal(0, 8, a.shape), np.kron(a, np.ones((2, 2)))):
        assert (ex.dhash(a) != ex.dhash(b)).sum() <= 6
    assert (ex.dhash(a) != ex.dhash(picture(2))).sum() > 15


def bits(*on):
    v = np.zeros(64, bool)
    v[list(on)] = True
    return v


def test_chains_belong_together():
    a, b, c, far = bits(), bits(*range(5)), bits(*range(10)), bits(*range(40))
    assert ex.groups([a, far, c, b], max_bits=5) == [0, 1, 0, 0]


def test_leaks():
    train = [ex.dhash(picture(s)) for s in range(5)]
    test = [ex.dhash(picture(99)), ex.dhash(picture(3) + rng.normal(0, 8, (96, 108)))]
    assert ex.leaks(train, test) == [1]
