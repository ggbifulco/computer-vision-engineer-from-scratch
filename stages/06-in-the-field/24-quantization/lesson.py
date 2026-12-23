"""Quantization: the same weights in fewer bits

Scales, zero points and calibration for smaller, faster models.
https://futureintelligence.space/academy/paths/computer-vision-engineer/quantization
"""
import numpy as np
rng = np.random.default_rng(0)

def quantize(w, bits, axis=None):
    qmax = 2 ** (bits - 1) - 1                              # 127 for int8, 7 for int4
    peak = np.abs(w).max() if axis is None else np.abs(w).max(axis=axis, keepdims=True)
    scale = peak / qmax
    q = np.clip(np.round(w / scale), -qmax, qmax).astype(np.int8)
    return q, scale

def grouped(w, bits, size=32):                              # one scale per 32 consecutive weights
    q, s = quantize(w.reshape(-1, size), bits, axis=1)
    return (q * s).reshape(w.shape)

W = rng.normal(0, 0.05, (256, 256))
W[7] *= 40                                                  # one loud output channel
x = rng.normal(size=(1000, 256))
quiet = np.arange(256) != 7
ref = (x @ W.T)[:, quiet]

def error(W_hat): return np.linalg.norm((x @ W_hat.T)[:, quiet] - ref) / np.linalg.norm(ref)

for bits in (8, 4):
    qt, st = quantize(W, bits); qc, sc = quantize(W, bits, axis=1)
    print(f"int{bits}: error on normal channels  per-tensor {error(qt * st):6.1%}   "
          f"per-channel {error(qc * sc):6.1%}   groups of 32 {error(grouped(W, bits)):6.1%}")
