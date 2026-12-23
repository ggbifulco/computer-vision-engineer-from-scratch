[Computer Vision Engineer from scratch](../../../README.md) / [In the field](../README.md)

# Quantization: the same weights in fewer bits

Scales, zero points and calibration for smaller, faster models.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/24-quantization/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/quantization)

## Why you need it

A model is often limited by memory and bandwidth, not arithmetic. Going from 16 to 4 bits cuts weights to a quarter: that can be the difference between a data-centre GPU and a laptop, or between 5 and 30 frames per second on a camera.

## How it works

Quantising means mapping real numbers onto a few integer levels: `integer = round(value / scale)`. To go back you multiply by the scale. The maximum error is half a scale step, so it all comes down to choosing small scales.

- **Symmetric**: real zero is integer zero. Suits weights.
- **Asymmetric**: adds a *zero point*, useful for positive-only activations.
- **Granularity**: per tensor, per channel or per group of weights. Finer means more accurate.
- **Post-training (PTQ)**: quick, needs a few hundred examples to calibrate activations.
- **Quantisation-aware training (QAT)**: simulates rounding and recovers quality when PTQ is not enough.

## Build it

We measure the effect of granularity on a matrix where one channel has much larger values than the others, a common situation in real networks.

```python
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
```

With a single scale the loud channel ruins the others, and at 4 bits it wipes them out entirely. One scale per channel solves the problem at 8 bits. At 4 bits a noticeable error remains, which smaller groups reduce: this is why 4-bit formats almost always use groups.

Run it: `python learn.py run 24`. On a laptop CPU it prints (times will differ):

```text
int8: error on normal channels  per-tensor  22.8%   per-channel   0.7%   groups of 32   0.5%
int4: error on normal channels  per-tensor 100.0%   per-channel  12.8%   groups of 32   9.8%
```

## In production

Do not write your own kernels: use `torchao` in PyTorch (the older `torch.ao.quantization` APIs are being moved there), ONNX Runtime tools for CPU and edge, GGUF formats for llama.cpp. Evaluate **on your task**, not on perplexity: quantised models sometimes degrade precisely on maths, code and less represented languages. And measure actual speed: fewer bits is not faster if the hardware lacks suitable instructions.

## Where it breaks

- **Calibrating on unrepresentative data.** Daytime images for calibration, a night camera in production: the scales are wrong.
- **Quantising everything.** First and last layers are often sensitive: keeping them at higher precision costs little.
- **Counting only weights.** In an LLM with long context the KV cache can exceed the quantised weights.

## Exercise: Integers with a zero point

Weights are roughly symmetric around zero, activations after a ReLU are not: a symmetric range wastes half of its codes on them. Implement affine quantisation, where real zero must be represented **exactly**, then multiply two integer matrices and recover the real result.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 24
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Quantise a model of yours to 8 bits and, if the runtime allows, 4. **Done when** you have a table with size, 95th percentile latency and task metric, plus five examples where the reduced version fails and the original does not.

## Check your understanding

**1. Roughly how much memory do the weights of a 7-billion-parameter model take at 4 bits?**

- **A.** 28 GB
- **B.** 14 GB
- **C.** 3.5 GB

<details>
<summary>Answer</summary>

**C.** 7 billion × half a byte. The KV cache comes on top during generation.

</details>

**2. Why is a scale per channel better than a single one?**

- **A.** One channel with large values would ruin everyone's precision
- **B.** It takes less space
- **C.** It is the only one supported

<details>
<summary>Answer</summary>

**A.** The scale follows the maximum value: one outlier wastes almost all levels.

</details>

## Go deeper

- [Hugging Face: Quantization concepts](https://huggingface.co/docs/transformers/quantization/concept_guide)
- [GPTQ](https://arxiv.org/abs/2210.17323)
- [AWQ](https://arxiv.org/abs/2306.00978)

---

[← 23. Vision-language models in practice](../../05-modern-vision/23-vision-language-models/README.md) &nbsp;·&nbsp; [25. From GPU to device: ONNX and edge →](../25-onnx-edge/README.md)
