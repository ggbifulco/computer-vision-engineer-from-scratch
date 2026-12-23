[Computer Vision Engineer from scratch](../../../README.md) / [Recognising](../README.md)

# Convolutions and receptive field

Sharing weights across space, and working out how much each neuron sees.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/09-convolutions/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/convolutions)

## Why you need it

A dense layer on a 224×224 colour photo with a thousand neurons has 150 million weights and must relearn "vertical edge" at every position. Convolution uses two facts about images: nearby pixels are related, and a cat is a cat wherever it sits.

## How it works

A small kernel slides over the image using the **same weights** everywhere. Each kernel yields a map: "how much of this pattern is here". With many kernels you get many channels, and later layers combine simple patterns into complex ones.

Three formulas to know:
- **Size**: `⌊(n + 2p − k) / s⌋ + 1`
- **Parameters**: `k · k · channels_in · channels_out + channels_out`
- **Receptive field**: at each layer it grows by `(k − 1) ×` the product of previous strides

The last answers a practical question: if the object is 200 pixels wide and the receptive field is 60, the model can never see it whole.

## Build it

Convolution from scratch, checked against PyTorch. Then the receptive field computed by formula and measured with gradients.

```python
import numpy as np, torch
from torch import nn
torch.manual_seed(0)

def conv2d(x, w, b, stride=1, pad=0):
    """x (Cin, H, W), w (Cout, Cin, k, k) -> (Cout, H', W')"""
    k = w.shape[-1]
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))[:, ::stride, ::stride]
    return np.einsum("chwij,ocij->ohw", win, w) + b[:, None, None]

layer = nn.Conv2d(3, 8, 3, stride=2, padding=1)
x = torch.randn(3, 32, 32)
mine = conv2d(x.numpy(), layer.weight.detach().numpy(), layer.bias.detach().numpy(), stride=2, pad=1)
assert np.allclose(mine, layer(x[None])[0].detach().numpy(), atol=1e-5)
print("matches PyTorch, output", mine.shape, "parameters", sum(p.numel() for p in layer.parameters()))
print("dense layer with the same output size:", 3 * 32 * 32 * mine.size)

def receptive_field(layers):                      # list of (kernel, stride)
    rf, jump = 1, 1
    for k, s in layers: rf += (k - 1) * jump; jump *= s
    return rf

specs = {"3 plain convs": [(3, 1)] * 3, "with two strides": [(3, 1), (3, 2), (3, 1), (3, 2), (3, 1)]}
for name, spec in specs.items():
    net = nn.Sequential(*[nn.Conv2d(1, 1, k, s, k // 2, bias=False) for k, s in spec])
    for p in net.parameters(): nn.init.ones_(p)
    img = torch.zeros(1, 1, 65, 65, requires_grad=True)
    out = net(img); out[0, 0, out.shape[2] // 2, out.shape[3] // 2].backward()   # which pixels matter?
    measured = int((img.grad[0, 0].abs().sum(0) > 0).sum())
    print(f"{name:17s} formula {receptive_field(spec)}, measured {measured}")
```

Run it: `python learn.py run 9`. On a laptop CPU it prints (times will differ):

```text
matches PyTorch, output (8, 16, 16) parameters 224
dense layer with the same output size: 6291456
3 plain convs     formula 7, measured 7
with two strides  formula 21, measured 21
```

## In production

Small devices use **separable** convolutions: first one per channel, then a 1×1 that mixes them. With 3×3 kernels they cost about 8-9 times less. To see further without losing resolution there is dilation, which widens the kernel by leaving gaps. The effective receptive field is still smaller than the theoretical one: central pixels weigh more.

## Where it breaks

- **Believing in perfect invariance.** With strides, shifting the image by one pixel can change the prediction. Augmentation helps.
- **Sizes that do not match** between encoder and decoder when the side is not divisible by 32.
- **Border effects.** Zero padding creates an artificial frame the model learns to recognise.

## Exercise: Pooling, upsampling and the bill

Complete your set of building blocks: max pooling, the transposed convolution that goes back up, and a function that tells how much a layer costs, so you can see why mobile networks split a convolution in two.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 9
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Work out the receptive field of each stage of a ResNet-18 and compare it with object sizes in a dataset of your choice. **Done when** you can say which stage should handle small, medium and large objects.

## Check your understanding

**1. Input 224×224, kernel 3, stride 2, padding 1. Output?**

- **A.** 224×224
- **B.** 112×112
- **C.** 111×111

<details>
<summary>Answer</summary>

**B.** ⌊(224 + 2 − 3) / 2⌋ + 1 = 112.

</details>

**2. Three 3×3 convolutions in a row see the same area as…**

- **A.** one 3×3
- **B.** one 9×9
- **C.** one 7×7, with fewer parameters

<details>
<summary>Answer</summary>

**C.** Each layer adds 2 pixels: 3 → 5 → 7. And you get three non-linearities instead of one.

</details>

## Go deeper

- [A guide to convolution arithmetic for deep learning](https://arxiv.org/abs/1603.07285)
- [CNN Explainer](https://poloclub.github.io/cnn-explainer/)

---

[← 8. When the network will not learn](../../02-neural-networks-from-scratch/08-training-debugging/README.md) &nbsp;·&nbsp; [10. ResNet: how to go deep →](../10-resnet/README.md)
