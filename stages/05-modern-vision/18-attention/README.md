[Computer Vision Engineer from scratch](../../../README.md) / [Modern vision](../README.md)

# Attention, one tensor at a time

Query, key, value, causal mask and multiple heads: the heart of every transformer.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 100 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/18-attention/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/attention)

## Why you need it

In "the bank raised its rates", the word "bank" gets its meaning from "rates". A layer that processes tokens one by one cannot know that. Attention lets each element gather information from the others and learn for itself which ones matter. It works for words, for patches of an image, for frames of a video.

## How it works

Each token produces three vectors. The **query** is the question it asks, the **key** is the label it shows, the **value** is the content it offers. Comparing query and key gives a score, softmax turns scores into weights, and the output is the average of the values with those weights.

- **Causal mask.** A text generator must not look at future tokens: their scores become minus infinity, hence zero weight.
- **Multiple heads.** The vector is split into parts and each runs its own attention. One may follow syntax, another references.
- **Position.** Attention alone ignores order. Positional information has to be added, today almost always as rotations applied to query and key (RoPE).

## Build it

Multi-head attention in NumPy, with two checks worth more than any explanation: weights sum to one, and changing the future does not change the past.

```python
import numpy as np
rng = np.random.default_rng(0)

def softmax(z):
    z = np.exp(z - z.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)

class MultiHeadAttention:
    def __init__(self, d, heads):
        assert d % heads == 0
        self.h, self.dk = heads, d // heads
        self.Wq, self.Wk, self.Wv, self.Wo = (rng.normal(0, d ** -0.5, (d, d)) for _ in range(4))

    def split(self, x):                                   # (n, d) -> (heads, n, dk)
        return x.reshape(len(x), self.h, self.dk).transpose(1, 0, 2)

    def __call__(self, x, causal=True):
        q, k, v = (self.split(x @ W) for W in (self.Wq, self.Wk, self.Wv))
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(self.dk)       # (heads, n, n)
        if causal:
            n = len(x)
            scores[:, np.triu(np.ones((n, n), bool), 1)] = -np.inf  # hide the future
        w = softmax(scores)
        out = (w @ v).transpose(1, 0, 2).reshape(x.shape)           # glue heads back
        return out @ self.Wo, w

attn = MultiHeadAttention(d=32, heads=4)
x = rng.normal(size=(6, 32))                              # 6 tokens
out, w = attn(x)
assert np.allclose(w.sum(-1), 1)

changed = x.copy(); changed[5] += 10                      # tamper with the last token
out2, _ = attn(changed)
print("past untouched :", np.allclose(out[:5], out2[:5]))
print("last one moved :", not np.allclose(out[5], out2[5]))
print("head 0 weights\n", w[0].round(2))
```

Run it: `python learn.py run 18`. On a laptop CPU it prints (times will differ):

```text
past untouched : True
last one moved : True
head 0 weights
 [[1.   0.   0.   0.   0.   0.  ]
 [0.87 0.13 0.   0.   0.   0.  ]
 [0.7  0.08 0.22 0.   0.   0.  ]
 [0.14 0.26 0.46 0.14 0.   0.  ]
 [0.23 0.23 0.02 0.17 0.35 0.  ]
 [0.15 0.05 0.49 0.19 0.03 0.09]]
```

## In production

In real projects you call `torch.nn.functional.scaled_dot_product_attention`, which picks the most efficient implementation available. During generation, keys and values of tokens already seen are kept in a **KV cache**: without it every new token would recompute everything. That cache is the main memory consumer of an LLM server and explains why many models share keys and values across groups of heads.

## Where it breaks

- **Mask off by one.** The model sees the answer, the loss falls suspiciously and generation is garbage.
- **Unmasked padding.** Empty tokens soak up attention and results depend on the length of the other examples in the batch.
- **Reading weights as explanations.** They show where information flows, not why the model decided.

## Exercise: The KV cache

Generating one token at a time, a naive transformer recomputes everything from the beginning. Implement causal attention, then a version that receives only the new tokens and reuses the keys and values it has already seen. Same numbers, far less work.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 18
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Add a KV cache: a function that processes one token at a time, reusing earlier keys and values. **Done when** the output matches the one computed on the whole sequence at once, within numerical precision.

## Check your understanding

**1. Why divide by the square root of d?**

- **A.** Because scores grow with d and saturate the softmax
- **B.** To save memory
- **C.** To make the matrix symmetric

<details>
<summary>Answer</summary>

**A.** With a saturated softmax the gradients are close to zero and training stalls.

</details>

**2. You double the sequence length. The cost of the attention matrix…**

- **A.** doubles
- **B.** stays the same
- **C.** quadruples

<details>
<summary>Answer</summary>

**C.** Every token looks at every other token: n × n.

</details>

## Go deeper

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

---

[← 17. Tracking: the same car, frame after frame](../../04-locating-and-following/17-tracking/README.md) &nbsp;·&nbsp; [19. Vision Transformer →](../19-vision-transformer/README.md)
