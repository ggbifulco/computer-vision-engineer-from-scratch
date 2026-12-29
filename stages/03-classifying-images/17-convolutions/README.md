[Computer Vision Engineer from scratch](../../../README.md) / [Classifying images](../README.md)

# Convolutional networks: recognising a thing wherever it is

An ordinary network learns a digit in one corner and no longer recognises it when it moves by two pixels. You build convolution from scratch, which solves the problem with fewer numbers to learn.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/17-convolutions/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/convolutions)

## Why you need it

You train a network to read handwritten digits. In the training photos the digit is always in the top left corner of the sheet. The network reaches 97.6% right answers. Then someone writes the number a little further along.

![The same digit, in another place on the sheet](figures/sheets.en.svg)

*For you it is the same 3. For the network it is an image never seen before.*

With a move of just two pixels accuracy collapses to 16.5%. Little better than guessing among ten digits. You could collect examples in every position, but you would need a huge number of them, and the same would go for every other object.

The problem lies in the shape of the network. **Convolutional networks** (CNNs) solve it with an idea taken from the lesson on filters: sliding a small window over the whole image. What is new is that you no longer choose the weights of the window, the network learns them.

By the end of the lesson you will have a network smaller than the first, which reads the digit anywhere on the sheet after seeing it only in the corner.

## How it works

### What is wrong with an ordinary layer

In a **fully connected** layer each neuron is linked to all the pixels, and each link has its own weight. Two consequences:

- **Nearness does not exist.** If you shuffled the pixels of all the images in the same way, the network would learn just as well. It does not know that two neighbouring pixels belong to the same stroke.
- **Each position must be learned from scratch.** The weights that recognise a curve in the corner are of no use in the middle.

And then the numbers are huge. A 224 × 224 colour photo has 150,528 values. Linking them to a thousand neurons takes 150 million weights, for the first layer alone.

### Two ideas to fix it

![Each neuron looks only at its neighbours, with the same weights everywhere](figures/wires.en.svg)

*At the bottom the pixels of a row, at the top the neurons. On the right the same colour means the same weight.*

1. **Look only at the neighbours.** To see whether there is an edge a few pixels around are enough.
2. **Use the same weights everywhere.** A vertical edge is made in the same way at the top left and at the bottom right. If you learn to recognise it once, it holds for the whole image.

It is exactly a sliding filter, like the blur or Sobel. In classical computer vision a person decides the nine numbers of the kernel. Here they start at random and are corrected by the gradient, like any other weight.

### Many channels in, many out

A photo has three channels, so the kernel must have three too: a little square of weights for red, one for green and one for blue. It multiplies everything and adds up: **one kernel produces a single number per position**, that is a grey image. It is called a **feature map**, and it says how much a certain pattern is present at each point.

![Each kernel looks at all the input channels and produces one map](figures/volume.en.svg)

*Here the three kernels are written by hand, to show the idea. In a network training chooses them. Photo by danielbuechele, CC BY 2.0.*

A layer has many kernels, for example 64, and produces 64 maps. The next layer receives them as if they were an image with 64 channels. That way it can combine them: "vertical edge here" plus "horizontal edge there" makes a corner. Layer after layer you go from edges to corners, to pieces of objects, to whole objects.

As a formula, the value of kernel number $o$ at position $(y, x)$ is:

$$\text{out}_o(y, x) = b_o + \sum_{c}\sum_{i, j} W_{o, c}(i, j)\;\text{in}_c(y + i,\; x + j)$$

- $c$ runs over the input channels;
- $i, j$ run over the little $k \times k$ square;
- $b_o$ is the **bias**, one number per kernel.

How many numbers to learn? $k \cdot k$ for each input channel, for each kernel, plus the biases:

$$\text{parameters} = k^2 \cdot C_{\text{in}} \cdot C_{\text{out}} + C_{\text{out}}$$

With a 3 × 3 kernel, from 3 to 64 channels: $9 \times 3 \times 64 + 64 = 1{,}792$. And the size of the photo does not appear: the same 1,792 numbers hold for an icon and for a poster.

### Borders and jumps

If the window has to stay entirely inside the image, at the margins you lose one pixel per side. To avoid it you add a frame of zeros, the **padding**. With kernel 3 and padding 1 the side stays the same.

Sometimes instead you *want* to shrink the image, to save computation and look at the bigger picture. One way is to move the window two pixels at a time: this is the **stride**.

![The kernel stops at the blue dots: with stride 2 it skips one position in two](figures/stride.en.svg)

*An image of side 7 and a 3 × 3 kernel, without padding.*

With side $n$, kernel $k$, padding $p$ and stride $s$, the side of the output is:

$$\left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1$$

The brackets with a foot mean "round down". With $n = 7$, $k = 3$, $p = 0$ and $s = 2$: $4 / 2 + 1 = 3$.

### Pooling: summing up

The other way to shrink is **pooling**. The map is divided into little squares and only one number is kept for each: the largest (**max pooling**) or the average. It has no weights.

At the end of a classifier the extreme version is used, **global pooling**: a single number is left of the whole map. If the map answers the question "is there a curve here?", its maximum answers "is there a curve anywhere?". It is this step that makes the answer independent of position.

### How much a neuron sees

A neuron of the first layer sees 3 × 3 pixels. One of the second looks at 3 × 3 neurons of the first, which together cover 5 × 5 pixels.

![How much of the image one number can see](figures/field.en.svg)

*Each 3 × 3 layer adds one pixel per side.*

This area is called the **receptive field**. At each layer it grows like this:

$$\text{new} = \text{old} + (k - 1) \cdot j$$

where $j$ is the product of the strides met **before** that layer. After a stride of 2, one step on the map is worth two pixels of the photo, so the field grows twice as fast.

It answers a very practical question: can the network see the whole object? If you look for lorries 200 pixels wide with a receptive field of 60, it will have to recognise them from a wheel.

## Build it

### Step 1: the digits on a sheet

We use almost 1,800 digits written by real people, tiny 8 × 8 images. `place` lays them on a black 20 × 20 sheet, wherever we like.

```python
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
torch.manual_seed(0); torch.set_num_threads(2)

digits = load_digits()                                       # 1,797 handwritten digits, 8 x 8
small = torch.tensor(digits.images, dtype=torch.float32) / 16
label = torch.tensor(digits.target)
order = torch.randperm(len(small), generator=torch.Generator().manual_seed(0))
train, test = order[:1300], order[1300:]

def place(images, row, col, size=20):
    """Put the 8 x 8 digits on a larger black sheet"""
    sheet = torch.zeros(len(images), 1, size, size)
    sheet[:, 0, row:row + 8, col:col + 8] = images
    return sheet

corner = place(small, 1, 1)                                  # always in the top left corner
print("sheets", tuple(corner.shape), "| training on", len(train), "| test on", len(test))
```
```text
sheets (1797, 1, 20, 20) | training on 1300 | test on 497
```

### Step 2: the network that cannot stand a move

A network with one hidden layer, like the one you have already built. We train it with the digits in the corner and test it elsewhere.

```python
def fit(net, X, y, epochs=30):
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(64):
            loss = F.cross_entropy(net(X[i]), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def accuracy(net, X, y):
    return (net(X).argmax(1) == y).float().mean().item()

dense = nn.Sequential(nn.Flatten(), nn.Linear(400, 64), nn.ReLU(), nn.Linear(64, 10))
fit(dense, corner[train], label[train])
for r, c in ((1, 1), (1, 3), (2, 6), (11, 11)):
    X = place(small[test], r, c)
    print(f"digit at ({r:>2}, {c:>2}): {accuracy(dense, X, label[test]):.1%}")
```
```text
digit at ( 1,  1): 97.6%
digit at ( 1,  3): 16.5%
digit at ( 2,  6): 8.2%
digit at (11, 11): 6.6%
```

In the known position it does very well, and this is just what makes the flaw dangerous: a test done with images like those of training would never show it.

### Step 3: convolution from scratch

It is `filter2d` from the lesson on filters, with two additions: more input channels and more kernels. In `einsum`, `c` is the input channel, `h` and `w` the position, `i` and `j` the little square, `o` the kernel. Whatever does not appear to the right of `->` is summed.

To be sure, we compare the result with PyTorch's, using the same weights.

```python
def conv2d(x, kernels, bias, stride=1, pad=0):
    """x (in, H, W), kernels (out, in, k, k) -> (out, new H, new W)"""
    k = kernels.shape[-1]
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))
    windows = windows[:, ::stride, ::stride]                 # skip positions
    return np.einsum("chwij,ocij->ohw", windows, kernels) + bias[:, None, None]

layer = nn.Conv2d(3, 8, 3, stride=2, padding=1)
x = torch.randn(3, 32, 32)
W, b = layer.weight.detach().numpy(), layer.bias.detach().numpy()
mine = conv2d(x.numpy(), W, b, stride=2, pad=1)
print("same as PyTorch:", np.allclose(mine, layer(x[None])[0].detach().numpy(), atol=1e-5))
print("kernels", W.shape, "| output", mine.shape)
```
```text
same as PyTorch: True
kernels (8, 3, 3, 3) | output (8, 16, 16)
```

A curiosity: mathematicians would say this is a *correlation*, because in true convolution the kernel should be flipped first. Since the weights are learned, nothing changes, and the name has stuck.

### Step 4: sizes and costs

The two formulas, in code.

```python
def side(n, k, stride=1, pad=0):
    return (n + 2 * pad - k) // stride + 1

def parameters(inside, outside, k):
    return k * k * inside * outside + outside

print("side 224, kernel 3, pad 1:", side(224, 3, 1, 1), "| with stride 2:", side(224, 3, 2, 1))
print(f"conv 3 -> 64:  {parameters(3, 64, 3):>14,} numbers to learn")
print(f"dense, same input and output: {224 * 224 * 3 * 224 * 224 * 64:,}")
```
```text
side 224, kernel 3, pad 1: 224 | with stride 2: 112
conv 3 -> 64:           1,792 numbers to learn
dense, same input and output: 483,385,147,392
```

1,792 numbers against 483 billion, to produce an output of the same size. An ordinary layer like that would not fit in the memory of any computer.

### Step 5: what pooling does

A signal with a single peak, before and after a move.

```python
line = torch.tensor([[0, 0, 0, 0, 1.0, 0, 0, 0]])[None]      # a signal with one peak
moved = torch.roll(line, 1, -1)
for name, v in (("peak", line), ("peak moved by one", moved)):
    print(f"{name:<18} max pool: {F.max_pool1d(v, 2)[0, 0].int().tolist()}",
          f"| global: {v.max().item():.0f}")
```
```text
peak               max pool: [0, 0, 1, 0] | global: 1
peak moved by one  max pool: [0, 0, 1, 0] | global: 1
```

Max pooling gave the same answer, because the peak stayed in the same pair. But it is no guarantee: one more step and it would have landed in the next one. The global maximum, on the other hand, never changes, wherever the peak is.

### Step 6: measuring the receptive field

`receptive_field` uses the formula. `measured` checks it with a trick: it asks the gradient which input pixels affect the neuron in the middle. If the gradient is zero, that pixel does not count.

```python
def receptive_field(layers):
    """How many input pixels one output number can see; layers = [(kernel, stride), ...]"""
    field, jump = 1, 1
    for k, stride in layers:
        field += (k - 1) * jump                              # each step is worth `jump` pixels
        jump *= stride
    return field

def measured(layers):
    """Same thing, asking the gradient which pixels matter"""
    net = nn.Sequential(*[nn.Conv2d(1, 1, k, s, k // 2, bias=False) for k, s in layers])
    for p in net.parameters():
        nn.init.ones_(p)
    img = torch.zeros(1, 1, 65, 65, requires_grad=True)
    out = net(img)
    out[0, 0, out.shape[2] // 2, out.shape[3] // 2].backward()
    return int((img.grad[0, 0].sum(0) > 0).sum())

for name, spec in (("3 layers", [(3, 1)] * 3), ("5 layers", [(3, 1)] * 5),
                   ("5 layers, two with stride 2", [(3, 1), (3, 2), (3, 1), (3, 2), (3, 1)])):
    print(f"{name:<28} formula {receptive_field(spec):>2} | measured {measured(spec):>2}")
```
```text
3 layers                     formula  7 | measured  7
5 layers                     formula 11 | measured 11
5 layers, two with stride 2  formula 21 | measured 21
```

With the same number of layers, two reductions take the field from 11 to 21 pixels. It is why almost all networks shrink the image along the way.

### Step 7: the test

Three convolutional layers, the global maximum and a final layer to choose among the ten digits. Trained **only** with the digits in the corner, like the first one.

```python
torch.manual_seed(0)
cnn = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
    nn.AdaptiveMaxPool2d(1), nn.Flatten(),                   # the strongest answer, wherever it is
    nn.Linear(64, 10))
fit(cnn, corner[train], label[train])
count = lambda net: sum(p.numel() for p in net.parameters())
print(f"numbers to learn: dense {count(dense):,} | convolutional {count(cnn):,}")
for r, c in ((1, 1), (1, 3), (2, 6), (11, 11)):
    X = place(small[test], r, c)
    print(f"digit at ({r:>2}, {c:>2}): dense {accuracy(dense, X, label[test]):6.1%}",
          f"| convolutional {accuracy(cnn, X, label[test]):.1%}")
```
```text
numbers to learn: dense 26,314 | convolutional 23,946
digit at ( 1,  1): dense  97.6% | convolutional 98.8%
digit at ( 1,  3): dense  16.5% | convolutional 98.8%
digit at ( 2,  6): dense   8.2% | convolutional 97.6%
digit at (11, 11): dense   6.6% | convolutional 98.0%
```

![Right answers for each position of the digit: dark is 0, bright is 100%](figures/places.en.svg)

*Each little square is a position of the digit. The one with the white border is the only one seen in training.*

With fewer weights than the first network, it reads the digit everywhere. It did not *learn* that position does not matter: that is written into its shape. It is an example of what is called an **inductive bias**, something true about the world put into the architecture, so it does not have to be discovered from the data.

### Step 8: what the filters look at

We take a 7 never seen before and look at the maps of the first layer.

```python
seven = place(small[test][label[test] == 7][:1], 6, 6)
with torch.no_grad():
    maps = F.relu(cnn[0](seven))[0]                          # what the 16 filters see
print("16 maps of", tuple(maps.shape[1:]))
for i in maps.amax((1, 2)).argsort(descending=True)[:4].tolist():
    r, c = divmod(maps[i].argmax().item(), 20)
    print(f"filter {i:>2} answers most strongly ({maps[i].max():.1f}) at row {r}, column {c}")
print("filter 15 is\n", cnn[0].weight[15, 0].detach().numpy().round(1))
```
```text
16 maps of (20, 20)
filter 15 answers most strongly (2.2) at row 10, column 9
filter  2 answers most strongly (1.9) at row 10, column 9
filter  5 answers most strongly (1.9) at row 9, column 10
filter  8 answers most strongly (1.8) at row 11, column 10
filter 15 is
 [[ 0.1  0.  -0.1]
 [ 0.3  0.5  0.5]
 [ 0.4  0.6  0.2]]
```

![What four of the sixteen learned filters see](figures/maps.en.svg)

*Each filter reacts to different parts of the same digit.*

Filter 15 has high weights in the middle and at the bottom: it responds to full strokes with emptiness above. Nobody asked it to, the gradient found it useful. With real photos and larger networks, filters very similar to Sobel often appear in the first layer, edges in all directions and blobs of colour.

Run it: `python learn.py run 17`.

## In production

### What a CNN looks like in practice

The scheme is almost always the same: as you go on, the image shrinks and the channels increase. You lose some "where" and gain in "what".

```python
block = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False),
                                   nn.BatchNorm2d(b), nn.ReLU())
net = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10))
x = torch.randn(1, 3, 224, 224)
for part in net:
    x = part(x)
    print(type(part).__name__, tuple(x.shape))
```

`BatchNorm2d` keeps the numbers of each channel in a comfortable range during training. We will look at it closely in the next lesson.

### Special convolutions

| Type | What it does | When it is needed |
|---|---|---|
| **1 × 1** | Combines the channels without looking at the neighbours | Changing the number of channels cheaply |
| **Depthwise separable** | First one filter per channel, then a 1 × 1 | Phones and small devices |
| **Dilated** | Widens the kernel leaving empty gaps | Seeing further without shrinking the image |
| **Transposed** | Enlarges the map instead of shrinking it | Segmentation and generation |

How much does the second one save? With a 3 × 3 kernel and from 128 to 128 channels, an ordinary one has $9 \times 128 \times 128 = 147{,}456$ weights. The separable one has $9 \times 128 + 128 \times 128 = 17{,}536$: more than eight times fewer.

### Few parameters does not mean fast

The weights are few, but they are used at every position. The work is counted in multiplications:

$$\text{multiplications} = k^2 \cdot C_{\text{in}} \cdot C_{\text{out}} \cdot H \cdot W$$

where $H$ and $W$ are the sides of the output. The first layer with 64 channels on a 224 × 224 photo has 1,728 weights but does 87 million multiplications. Doubling the side of the image multiplies the work by four. That is why resolution is the first lever to touch when a model is slow.

## Where it breaks

- **Believing position never matters.** With stride and pooling, moving the photo by one pixel can change the answer a little. That is why you still train with moved images, as you will see in data augmentation.
- **Expecting it to recognise rotated or larger objects.** Convolution helps only with moves. A 6 upside down is still a 9.
- **Receptive field too small.** The network learns details, such as the texture of fur, and not the shape. Do the sum before training.
- **Sizes that do not add up.** With five halvings the side must be divisible by 32, otherwise whoever has to rebuild the image ends up with one pixel more or less.
- **Shrinking too much too soon.** An object 8 pixels wide, after three reductions, is a single pixel.
- **Flattening instead of pooling.** If at the end you use `Flatten` without global pooling, the final layer goes back to learning each position from scratch, and the network accepts only one image size.

## Key terms

| Term | What it means |
|---|---|
| Fully connected | A layer in which each neuron is linked to all the inputs |
| Convolution | Sliding a kernel over the image, with learned weights |
| Feature map | The output of a kernel: how much a pattern is present at each point |
| Weight sharing | The same numbers used at every position |
| Padding | The frame added so as not to lose the borders |
| Stride | How many pixels the window moves each time |
| Pooling | Summing up an area with a single number |
| Global pooling | Summing up the whole map with a single number |
| Receptive field | The area of the image a neuron can see |
| Inductive bias | Something true about the world put into the shape of the network |
| Depthwise separable | A convolution split into two steps, cheaper |

## Exercise: Pooling, enlarging a map and working out the cost

In the lesson you wrote the convolution. Complete the toolbox: how a map is summed up, how it is enlarged and how much a layer costs.

- **`max_pool`** keeps the largest value of each window. *Hint: `sliding_window_view` as in the convolution, then skip positions with the stride.*
- **`conv_transpose`** enlarges the map: each input pixel leaves a stamp on the output, that is the kernel multiplied by its value. *Hint: start from a matrix of zeros and add; where stamps overlap the values add up.*
- **`cost`** counts weights and multiplications. *Hint: each weight is used once for each position of the output. With `separable=True` there are two layers.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 17
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A 32 × 32 colour image, `Conv2d(3, 16, 5, stride=2, padding=2)`. How big is the output, and how many parameters does the layer have? *Hint: check with `sum(p.numel() for p in layer.parameters())`.*
2. **Without the global maximum.** In step 7 remove `AdaptiveMaxPool2d` and adapt the final layer. What happens to the new positions? *Hint: after `Flatten` there are 64 × 20 × 20 values.*
3. **With the stride.** Put `stride=2` in the second layer and redo the table of positions. Do even and odd rows give the same result? *Hint: try all the columns from 0 to 12.*
4. **Larger digits.** Double the size of the digits with `repeat_interleave` and try them without retraining. *Hint: you need a larger sheet, and the network accepts it.*

**Done when** you have computed the receptive field of each stage of a ResNet-18 and can say which one suits the small, medium and large objects of a dataset you chose.

## Check your understanding

**1. Why does a fully connected network fail to recognise a digit moved by two pixels?**

- **A.** Because the digit became smaller
- **B.** Because each pixel has its own weights: those in the new position never learned anything
- **C.** Because the learning rate was wrong

<details>
<summary>Answer</summary>

**B.** For that network the image is a list of numbers with no notion of nearness. Moving the digit turns it into a completely different list.

</details>

**2. How many weights does each kernel of a `Conv2d(3, 64, 3)` layer have, without the bias?**

- **A.** 9
- **B.** 27
- **C.** 64

<details>
<summary>Answer</summary>

**B.** The kernel is 3 × 3 but looks at all 3 input channels: 3 × 3 × 3 = 27. The 64 are the kernels.

</details>

**3. Image of side 224, kernel 3, padding 1, stride 2. How long is the side of the output?**

- **A.** 224
- **B.** 112
- **C.** 111

<details>
<summary>Answer</summary>

**B.** (224 + 2 − 3) / 2 = 111.5, rounded down to 111, plus 1: 112.

</details>

**4. The objects you look for are 200 pixels wide and the receptive field is 60. What happens?**

- **A.** Nothing, only the number of channels matters
- **B.** The model is faster
- **C.** No neuron sees the whole object: it decides from a piece

<details>
<summary>Answer</summary>

**C.** You need more layers, or some reduction in resolution that makes the area seen grow faster.

</details>

**5. What is the global max pooling at the end of the network for?**

- **A.** It keeps the strongest answer of each map and forgets where it was
- **B.** It increases the resolution
- **C.** It removes noise from the image

<details>
<summary>Answer</summary>

**A.** To say "it is a 7" it does not matter where it is. To find it in the image, though, position is needed, and this step is skipped.

</details>

## Go deeper

- [CNN Explainer: a network you can click on](https://poloclub.github.io/cnn-explainer/)
- [A guide to convolution arithmetic for deep learning](https://arxiv.org/abs/1603.07285)
- [CS231n: Convolutional Neural Networks](https://cs231n.github.io/convolutional-networks/)

---

[← 16. The network does not learn: how to find the problem](../../02-neural-networks-from-scratch/16-training-debugging/README.md) &nbsp;·&nbsp; [18. ResNet: how to train very deep networks →](../18-resnet/README.md)
