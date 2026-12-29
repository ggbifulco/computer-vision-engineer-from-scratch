[Computer Vision Engineer from scratch](../../../README.md) / [Computer vision in production](../README.md)

# Quantization: smaller models

A model that takes 16 GB can fit in 4, almost without losing quality. You see how millions of weights are rounded, why a single number can ruin everything and how to remedy it.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 95 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/38-quantization/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/quantization)

## Why you need it

You want to use an open model with 8 billion weights on your laptop. You download the file: 16 GB. The computer has 16 in all, and it does not even start.

Every weight is a decimal number, written with 16 bits. A **bit** is a digit worth 0 or 1, and with 16 bits you can tell apart about 65,000 values. But is all that precision really needed? If a weight is 0.3127, does it change anything to write 0.3?

Almost nothing, it turns out. Writing each weight with 4 bits, that is with only **16 possible values**, the model goes down to 4 GB, fits in the laptop, and on many tasks answers almost as before. This compression is called **quantization**, and it is the reason why today language models can be used on a phone.

There is a second advantage too. To write each token, an LLM has to read **all** its weights from memory. If they are four times smaller, they are read four times faster.

In this lesson you will see:

- how to turn a decimal number into a small integer, and back;
- how much error you introduce, depending on the bits;
- why a single abnormal value can ruin a whole matrix;
- what really happens to a network, by measuring it;
- how to teach a network to put up with the rounding.

You need the lessons on matrices and on the first neural network.

## How it works

### The memory sum

$$
\text{bytes} = \frac{\text{number of weights} \times \text{bits per weight}}{8}
$$

You divide by 8 because a byte is made of 8 bits. With 8 billion weights: 16 GB at 16 bits, 8 GB at 8 bits, 4 GB at 4 bits.

### A ruler with few marks

Quantizing is like measuring with a ruler that has only a few marks: every value is moved to the nearest mark.

![Every weight moves to the nearest position](figures/ruler.en.svg)

*The file stores the integers at the bottom, plus the distance between two marks.*

The distance between two marks is called the **scale** ($s$). To go from the weight $w$ to the integer $q$ and back:

$$
q = \text{round}\left(\frac{w}{s}\right) \qquad\qquad \hat{w} = q \cdot s
$$

- $q$ is the integer that is stored;
- $\hat{w}$ (read "w hat") is the rebuilt weight, almost equal to the original.

And the scale? With 4 bits the integers go from −7 to 7. We want the largest weight to end up on the last mark:

$$
s = \frac{\max |w|}{2^{\,b-1} - 1}
$$

With $b = 4$ the denominator is $2^3 - 1 = 7$. If the largest weight, ignoring the sign, is 0.70, the scale is 0.10. The weight 0.31 becomes $0.31 / 0.10 = 3.1$, rounded to 3. Going back: 0.30. Error: 0.01.

The maximum error is **half a mark**, that is $s/2$. So the whole game is about having small scales.

### How many bits?

![Fewer bits, fewer levels, more error](figures/bits.en.svg)

*The error is the average one on the weights, relative to their size.*

Each bit less halves the marks, and so roughly doubles the error. At 8 bits it is negligible. At 4 bits it is 20% on the single weights: it looks huge, but a network adds up hundreds of contributions, and the errors, some up and some down, largely cancel out. Below 4 bits the cancelling is no longer enough.

### The enemy: an abnormal value

The scale depends on the **largest** weight. A single very high value is enough to widen all the marks:

![One weight that is too large ruins all the others](figures/loud.en.svg)

*At the top almost all the weights fall on the zero mark: their information is lost.*

In real networks it happens often: certain channels have much larger values than others. The remedy is to use **more scales**:

| | One scale for… | Where it is used |
|---|---|---|
| per tensor | the whole matrix | almost never, for weights |
| per channel | each row | at 8 bits |
| per group | 32 or 128 consecutive weights | at 4 bits |

A sum by hand, with 4 bits. Four weights: 0.10, −0.05, 0.07 and **2.80**.

- **A single scale.** The largest is 2.80, so the scale is $2.80 / 7 = 0.40$. The first weight becomes $0.10 / 0.40 = 0.25$, which rounds to 0. The other two small ones become 0 too. Three weights out of four have vanished.
- **Two groups of two.** In the first group the largest is 0.10, and the scale is $0.10 / 7 \approx 0.014$. The weight 0.10 becomes 7 and is exact, −0.05 becomes −4 and comes back as −0.057. In the second group there is still 2.80, and 0.07 is lost.

The abnormal value still ruins somebody, but only the companions in its own group. The smaller the groups, the fewer the victims, and the more scales have to be stored.

### And the values passing through the network?

Besides the weights you can quantize the **activations**, that is the intermediate values. They have two more difficulties.

The first: often they are not symmetric. After a ReLU they are all positive or zero, and half the marks would go unused.

![With values that are never negative, half the positions would be useless](figures/asymmetric.en.svg)

*The ruler is shifted: the integer that stands for zero is called the* zero point*.*

The second: they change with every input, so you do not know the largest value in advance. You run a few hundred real examples and observe: this is **calibration**.

### Before or after training?

- **After** (PTQ, *post-training quantization*): you take a finished model and round it. It takes minutes. It is the normal choice.
- **During** (QAT, *quantization-aware training*): the network trains already seeing the rounded weights, and learns to live with them. It costs an extra training run, but recovers quality when the bits are very few.

## Build it

### Step 1: how much space

```python
def gigabytes(billions, bits): return billions * bits / 8

print("billions of weights   16 bit    8 bit    4 bit")
for size in (1, 8, 32, 70):
    print(f"{size:12d}         " + " ".join(f"{gigabytes(size, b):5.1f} GB" for b in (16, 8, 4)))
```
```text
billions of weights   16 bit    8 bit    4 bit
           1           2.0 GB   1.0 GB   0.5 GB
           8          16.0 GB   8.0 GB   4.0 GB
          32          64.0 GB  32.0 GB  16.0 GB
          70         140.0 GB  70.0 GB  35.0 GB
```

A 70-billion model goes from a machine with several GPUs to a single 48 GB card.

### Step 2: five weights, by hand

The same numbers as on the ruler.

```python
import numpy as np

w = np.array([0.31, -0.70, 0.02, 0.55, -0.12])
top = 7                                          # with 4 bits, integers from -7 to 7
scale = np.abs(w).max() / top
q = np.round(w / scale).astype(int)
print("scale    ", round(scale, 3))
print("weights  ", w)
print("integers ", q)
print("back     ", (q * scale).round(2))
print("error    ", (q * scale - w).round(2), " at most", round(scale / 2, 2))
```
```text
scale     0.1
weights   [ 0.31 -0.7   0.02  0.55 -0.12]
integers  [ 3 -7  0  6 -1]
back      [ 0.3 -0.7  0.   0.6 -0.1]
error     [-0.01  0.   -0.02  0.05  0.02]  at most 0.05
```

The weight 0.02 has become zero: smaller than half a mark, it has vanished. The largest weight, −0.70, is exact by construction.

### Step 3: the error as the bits change

`quantize` goes there and back in one go and returns the rounded weights. `error` compares the norm of the difference with that of the original. `np.where(peak == 0, 1, peak)` avoids dividing by zero if a row is all zeros.

```python
rng = np.random.default_rng(0)

def quantize(w, bits, axis=None):
    """One scale for everything (axis None) or per row (axis 1). Returns the rounded weights."""
    top = 2 ** (bits - 1) - 1
    peak = np.abs(w).max(axis=axis, keepdims=axis is not None)
    scale = np.where(peak == 0, 1, peak) / top
    return np.clip(np.round(w / scale), -top, top) * scale

def error(w, w_hat): return np.linalg.norm(w - w_hat) / np.linalg.norm(w)

weights = rng.normal(0, 0.05, (256, 256))
for bits in (8, 6, 4, 3, 2):
    levels = len(np.unique(quantize(weights, bits)))
    print(f"{bits} bits: {levels:3d} levels, error {error(weights, quantize(weights, bits)):6.1%}")
```
```text
8 bits: 208 levels, error   1.1%
6 bits:  56 levels, error   4.4%
4 bits:  15 levels, error  19.5%
3 bits:   7 levels, error  45.7%
2 bits:   3 levels, error  97.0%
```

At 2 bits only three values are left: minus one, zero, one (times the scale). The error is almost as large as the weights themselves.

### Step 4: one row that ruins the others

We multiply a single row by 40 and look at the error on the **other** 255, which we have not touched.

```python
def grouped(w, bits, size=32):                   # one scale for every 32 weights in a row
    return quantize(w.reshape(-1, size), bits, axis=1).reshape(w.shape)

loud = weights.copy()
loud[7] *= 40                                    # one row with values 40 times larger
quiet = np.arange(256) != 7                      # we look at the error on the other 255
print("error on the 255 normal rows    one scale   one per row   one per 32 weights")
for bits in (8, 4):
    got = [error(loud[quiet], f(loud, bits)[quiet])
           for f in (quantize, lambda w, b: quantize(w, b, axis=1), grouped)]
    print(f"{bits} bits                          " + "      ".join(f"{e:7.1%}" for e in got))
for size in (32, 128):
    print(f"a 16-bit scale every {size} weights costs {16 / size:.2f} extra bits each")
```
```text
error on the 255 normal rows    one scale   one per row   one per 32 weights
8 bits                            22.8%         0.7%         0.5%
4 bits                           100.0%        12.8%         9.8%
a 16-bit scale every 32 weights costs 0.50 extra bits each
a 16-bit scale every 128 weights costs 0.12 extra bits each
```

With a single scale, at 4 bits, the error is **100%**: all the other weights have become zero. With one scale per row the problem disappears, and with one every 32 weights it goes down further. The scales must be stored too: a 16-bit one every 32 weights adds half a bit per weight. That is why a "4-bit" file really takes about 4.5.

### Step 5: the activations

Never-negative values, at 8 bits. Then an experiment on calibration: the limits were chosen with "daytime" data, and the network works "at night", with values three times larger.

```python
def affine(x, bits=8):
    """Asymmetric: from minimum to maximum. The zero point is the integer that stands for 0."""
    low, high = min(x.min(), 0), max(x.max(), 0)
    scale = (high - low) / (2 ** bits - 1)
    zero = round(-low / scale)
    return (np.clip(np.round(x / scale) + zero, 0, 2 ** bits - 1) - zero) * scale

activations = np.maximum(rng.normal(0, 1, 100_000), 0)      # after a ReLU: never negative
print(f"symmetric  {error(activations, quantize(activations, 8)):.2%}")
print(f"asymmetric {error(activations, affine(activations)):.2%}")
night, day = activations * 3, activations                   # calibrated on day, used on night
limit = day.max()
print(f"calibrated on the wrong data: {np.mean(night > limit):.1%} of the values are cut off, "
      f"error {error(night, np.minimum(night, limit)):.0%}")
```
```text
symmetric  0.97%
asymmetric 0.48%
calibrated on the wrong data: 7.8% of the values are cut off, error 24%
```

Shifting the ruler halves the error: it is like gaining a bit for free. The last line shows the risk: 8% of the values are **cut off** at the limit, and the error goes from half a point to 24%. It is what a camera calibrated only with daytime images risks.

### Step 6: what changes for a real network?

So far we have looked at the weights. But what counts is the task. We train a network on 1,200 handwritten digits and count how many of the other 597 it recognises, before and after.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn
torch.manual_seed(0)

X, y = load_digits(return_X_y=True)              # 1,797 handwritten digits, 8x8 pixels
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
order = torch.randperm(len(X)); train, test = order[:1200], order[1200:]

net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
opt = torch.optim.Adam(net.parameters(), lr=0.01)
for _ in range(300):
    loss = nn.functional.cross_entropy(net(X[train]), y[train])
    opt.zero_grad(); loss.backward(); opt.step()

def accuracy(weights):
    hidden = torch.relu(X[test] @ weights[0].T + net[0].bias)
    return ((hidden @ weights[1].T + net[2].bias).argmax(1) == y[test]).float().mean().item()

trained = [net[0].weight.detach(), net[2].weight.detach()]
print(f"original: {accuracy(trained):.1%}")
for bits in (8, 4, 3, 2):
    small = [torch.tensor(quantize(w.numpy(), bits, axis=1), dtype=torch.float32) for w in trained]
    print(f"{bits} bits:   {accuracy(small):.1%}")
```
```text
original: 96.3%
8 bits:   96.3%
4 bits:   95.6%
3 bits:   95.0%
2 bits:   81.1%
```

At 8 bits nothing changes. At 4 bits the error on the weights is considerable, and yet the network loses less than a point. At 2 bits it collapses.

Be careful not to generalise: it is a tiny network, with an easy task. The trend is typical, the numbers are not.

### Step 7: training with the rounding

Rounding is a staircase function: its slope is zero almost everywhere, so the gradient does not get through and the network cannot learn. The trick is called the **straight-through estimator**: going forward you round, going back you pretend nothing happened. In code it is `w + (rounded - w).detach()`: the value is the rounded one, but for the gradient only `w` is left.

```python
def fake_quant(w, bits):
    """Rounded going forward; going back, the gradient passes as if we had not rounded."""
    top = 2 ** (bits - 1) - 1
    scale = w.detach().abs().max(dim=1, keepdim=True).values / top
    rounded = torch.clamp(torch.round(w / scale), -top, top) * scale
    return w + (rounded - w).detach()

aware = [w.clone().requires_grad_() for w in trained]
opt = torch.optim.Adam(aware, lr=0.002)
for _ in range(300):
    hidden = torch.relu(X[train] @ fake_quant(aware[0], 2).T + net[0].bias.detach())
    out = hidden @ fake_quant(aware[1], 2).T + net[2].bias.detach()
    loss = nn.functional.cross_entropy(out, y[train])
    opt.zero_grad(); loss.backward(); opt.step()

after = [fake_quant(w, 2).detach() for w in aware]
left = np.unique(after[0][0].numpy().round(2))
print("values left in the first row:", left)
print(f"2 bits, rounded after training:   {accuracy(small):.1%}")
print(f"2 bits, rounding during training: {accuracy(after):.1%}")
```
```text
values left in the first row: [-0.97  0.    0.97]
2 bits, rounded after training:   81.1%
2 bits, rounding during training: 94.6%
```

![Digits recognised, at each number of bits](figures/accuracy.en.svg)

*With only three possible values per weight, the network trained on purpose gets almost back to the starting level.*

From 81% to 95%, with the same 2 bits. The network has found a different solution, which works even with coarse weights. It cost another round of training, with the original data: that is why it is done only when needed.

Run it: `python learn.py run 38`.

## In production

### Usually, you download a ready-made model

For the most used open models, others have already quantized and published them. The format depends on where you will use it:

| Where | What to look for |
|---|---|
| laptop, CPU, Mac | **GGUF**, with llama.cpp and the programs that use it |
| server with a GPU | a model already quantized for your server, for example AWQ, GPTQ or 8-bit |
| experiments in Python, QLoRA | bitsandbytes, quantized while loading |
| phone, camera | the chip maker's tools, or ONNX Runtime |

With the Transformers library a few lines are enough:

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16),
    device_map="auto",
)
```

This field changes quickly. Before choosing a library check that it is still being developed: in 2026, for example, torchao announced that it is cutting back on new features and will just maintain what exists.

### Methods cleverer than rounding

**GPTQ** rounds the weights one at a time and corrects the following ones to compensate for the error just made. **AWQ** observes which channels matter most, looking at the activations, and protects them. Both use some examples to calibrate and, at 4 bits, do better than the simple rounding you wrote. You build them from scratch in the lesson "Advanced quantization" of the AI Engineer path.

### Measuring on your own task

The average is misleading. A 4-bit model may lose half a point in general and ten in mathematics, in code or in the languages less present in training. Rerun **your** evals on original and compressed, and read the cases where only the second is wrong.

### Smaller does not always mean faster

4-bit weights are read faster, but before being multiplied they must be brought back to a form the card can use. If the hardware has suitable instructions, you gain. Otherwise you save memory and that is all. The only way to know is to measure on the real machine.

### A simple plan

Start from 8 bits: almost always indistinguishable. If it is not enough, move to 4 bits by groups, with a method that calibrates. If quality falls too much, ask yourself whether a **smaller** model at 8 bits is not better than a large one at 3.

## Where it breaks

**Calibrating with any old data.** English sentences from Wikipedia for a model that will answer Italian customers. Use examples taken from your case, even just 200.

**Quantizing everything.** The first and the last layer are often the most delicate, and weigh little on the total. Leaving them at 16 bits costs almost nothing.

**Counting only the weights.** With long conversations, the memory used to remember them (the KV cache) can exceed that of the compressed weights.

**Quantizing twice.** Converting a file already at 4 bits into another format adds up the errors. Always start again from the original.

**Fine-tuning on rounded weights, then merging.** A QLoRA adapter must be merged with the original 16-bit model and quantized again, not added to the 4-bit one.

**Overflow in the integers.** 100 × 100 does not fit in 8 bits. Products are accumulated in 32-bit integers: it is what you will do in the exercise.

**Trusting a single question.** "I asked it the capital of France and it answered well." The differences appear in the hard cases.

## Key terms

| Term | What it means |
|---|---|
| **Quantization** | Writing numbers with fewer bits, rounding them to a few values. |
| **Scale** | The distance between two neighbouring values. |
| **Zero point** | The integer that stands for zero, when the ruler is shifted. |
| **Per channel / per group** | One scale for each row, or every few weights. |
| **Outlier** | A number much larger than the others. |
| **Calibration** | Observing real data to choose the limits. |
| **PTQ / QAT** | Quantizing after training, or taking it into account during. |
| **Straight-through estimator** | Rounding forward and ignoring the rounding backward. |
| **GGUF** | A file format for compressed models, widely used on personal computers. |

## Exercise: Integers with a zero point

After a ReLU the values are never negative: with a symmetric ruler, half the positions would be wasted. Write the version with the **zero point**, which shifts the ruler.

- **`affine_params`** finds scale and zero point for the 256 values from 0 to 255. The real zero must be represented **exactly**: that is why the interval is always widened to include it, and the zero point is an integer.
- **`quantize`** and **`dequantize`** go there and back. Whatever exceeds the limits stops at the limit: in `uint8`, without `clip`, 256 would become 0.
- **`int_matmul`** multiplies two matrices of integers, as a chip does. *Hint: first subtract the two zero points and do the sum in `int32`. At the end multiply by the two scales.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 38
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Easy.** Quantize by hand, at 3 bits, the weights 0.9, −0.3, 0.5 and 0.1. Then check with the code. *Hint: with 3 bits the integers go from −3 to 3, so the scale is 0.3.*
2. **Easy.** In step 4 try groups of 16, 64 and 256 weights. How do the error and the extra space change? *Hint: `grouped(loud, 4, size=…)`. Put the two values in a table.*
3. **Medium.** Instead of the maximum use as limit the 99.9th percentile of the weights, cutting off whatever exceeds it. Does the error fall at 4 bits? *Hint: cutting a few large values makes all the other marks finer. Try 99 and 95 too.*
4. **Hard.** Take a small open model, at 16 bits and at 4. Compare space, speed and result on 100 questions from your task. *Hint: look for at least five cases where the original answers well and the compressed one does not. What do they have in common?*

**Done when** you have a table with size, time and quality, and can say whether the compressed version is good enough for your case.

## Check your understanding

**1. How many GB do the weights of an 8-billion-parameter model take at 4 bits?**

- **A.** 32
- **B.** 4
- **C.** 16

<details>
<summary>Answer</summary>

**B.** 8 billion × 4 bits = 32 billion bits, that is 4 billion bytes.

</details>

**2. A single weight is 40 times larger than the others and you use one scale. What happens?**

- **A.** Nothing, it is just one
- **B.** That weight gets cut off
- **C.** The scale adapts to it, and almost all the others become zero

<details>
<summary>Answer</summary>

**C.** The available positions are spread up to the largest value, and the others all fall near zero.

</details>

**3. Why do 4-bit formats use one scale for every 32 or 128 weights?**

- **A.** Because each group has the scale that suits its values
- **B.** To make the file smaller
- **C.** To avoid negative numbers

<details>
<summary>Answer</summary>

**A.** The scales take some extra space, but the error falls.

</details>

**4. What is calibration?**

- **A.** Redoing the training from scratch
- **B.** Running real examples to see the range of values the activations take
- **C.** Choosing the number of bits

<details>
<summary>Answer</summary>

**B.** If the examples do not look like production ones, the limits will be wrong.

</details>

**5. You have quantized the model to 4 bits. How do you decide whether it is fine?**

- **A.** You check whether the file is smaller
- **B.** You rerun your evals and compare with the original
- **C.** You trust the author's table

<details>
<summary>Answer</summary>

**B.** The loss depends on the task: often small on average and large in certain cases.

</details>

## Go deeper

- [Hugging Face: Quantization concepts](https://huggingface.co/docs/transformers/quantization/concept_guide)
- [GPTQ](https://arxiv.org/abs/2210.17323)
- [AWQ](https://arxiv.org/abs/2306.00978)

---

[← 37. OCR: reading text and documents](../../06-transformers-and-multimodal-models/37-ocr-documents/README.md) &nbsp;·&nbsp; [39. From laptop to device: ONNX, TensorRT and int8 →](../39-onnx-edge/README.md)
