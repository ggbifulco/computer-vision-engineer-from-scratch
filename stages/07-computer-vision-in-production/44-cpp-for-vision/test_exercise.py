from helpers import load

ex = load(__file__)

import ctypes

import numpy as np

rng = np.random.default_rng(0)


def p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def test_count_bright():
    lib = ex.build(ex.count_bright())
    photo = rng.integers(0, 256, (60, 80), np.uint8)
    assert lib.count_bright(p(photo), 60, 80, 80, 200) == (photo > 200).sum()
    crop = photo[5:50, 10:33]  # a window: its rows are still 80 bytes apart
    assert lib.count_bright(p(crop), 45, 23, crop.strides[0], 100) == (crop > 100).sum()


def test_blur():
    lib = ex.build(ex.blur())
    a = rng.integers(200, 256, (20, 31), np.uint8)
    out = np.zeros_like(a)
    lib.blur(p(a), p(out), 20, 31)
    good = a.copy()
    good[1:-1, 1:-1] = sum(a[1 + i : 19 + i, 1 + j : 30 + j].astype(int) for i in (-1, 0, 1) for j in (-1, 0, 1)) // 9
    assert (out == good).all()


def test_brighten():
    lib = ex.build(ex.brighten())
    for amount in (60, -60):
        a = np.arange(256, dtype=np.uint8)
        lib.brighten(p(a), 256, amount)
        assert (a == np.clip(np.arange(256) + amount, 0, 255)).all()


def simple_nms(b, s, limit):
    keep = []
    for i in np.argsort(-s):
        ok = True
        for k in keep:
            w = min(b[i, 2], b[k, 2]) - max(b[i, 0], b[k, 0])
            h = min(b[i, 3], b[k, 3]) - max(b[i, 1], b[k, 1])
            both = max(w, 0) * max(h, 0)
            area = np.prod(b[i, 2:] - b[i, :2]) + np.prod(b[k, 2:] - b[k, :2])
            ok = ok and both / (area - both) <= limit
        if ok:
            keep.append(int(i))
    return keep


def test_nms():
    lib = ex.build(ex.nms())
    for n in (0, 1, 40):
        corner = rng.uniform(0, 50, (n, 2))
        b = np.hstack([corner, corner + rng.uniform(5, 30, (n, 2))]).astype(np.float32)
        s, keep = rng.random(n).astype(np.float32), np.zeros(max(n, 1), np.int32)
        k = lib.nms(p(b), p(s), n, ctypes.c_float(0.4), p(keep))
        assert keep[:k].tolist() == simple_nms(b, s, 0.4)
