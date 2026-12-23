from helpers import load

ex = load(__file__)

import numpy as np

rng = np.random.default_rng(0)
W = [rng.normal(size=(8, 8)) for _ in range(3)]
x = rng.normal(size=(10, 8))


def test_future_does_not_leak():
    changed = x.copy()
    changed[6:] += 5
    a, b = ex.causal_attention(x, *W), ex.causal_attention(changed, *W)
    assert np.allclose(a[:6], b[:6])
    assert not np.allclose(a[6:], b[6:])


def test_first_token_sees_only_itself():
    assert np.allclose(ex.causal_attention(x, *W)[0], x[0] @ W[2])


def test_one_token_at_a_time():
    cache = ex.CachedAttention(*W)
    out = np.concatenate([cache.step(x[i:i + 1]) for i in range(10)])
    assert np.allclose(out, ex.causal_attention(x, *W))


def test_prompt_then_tokens():
    cache = ex.CachedAttention(*W)
    out = np.concatenate([cache.step(x[:6]), cache.step(x[6:7]), cache.step(x[7:])])
    assert np.allclose(out, ex.causal_attention(x, *W))
    assert cache.k.shape == (10, 8)
