[Computer Vision Engineer from scratch](../../../README.md) / [Transformers and multimodal models](../README.md)

# Vision Transformer: reading a photo like a sentence

You cut a photo into small squares, line them up and give them to the transformer used for text. You build it, discover that without positions it does not know where the pieces are and understand when a CNN is still the better choice.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/32-vision-transformer/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-transformer)

## Why you need it

In the lesson on attention you saw how a transformer reads a sentence: each word looks at the others and decides which ones matter. In 2020 someone asked a simple question. What if the "words" were pieces of a photo?

![A photo becomes a sentence of patches](figures/patches.en.svg)

*Here the photo is divided into 49 pieces, the real one into 196. Photo by vultilion, CC BY 2.0.*

It works, almost without changing anything. It is called **Vision Transformer**, or **ViT**, and today it is inside almost everything you will meet in the rest of the module: CLIP, DINO, SAM, the models that answer questions about photos. The reason is practical: if text and images use the same network, putting them together becomes easy.

But it is not always the right choice. In this lesson you build one and compare it with a CNN: with 50 photos the CNN gets 89% right and the ViT 45%. Understanding why will tell you when to use one and when the other.

## How it works

### From the photo to the tokens

A transformer wants a sequence of vectors. A 224 × 224 photo has 50,176 pixels, too many to compare them all with each other. So it is cut into **patches**, small squares of 16 × 16 pixels:

$$\frac{224}{16} \times \frac{224}{16} = 14 \times 14 = 196 \text{ patches}$$

Each patch contains $16 \times 16 \times 3 = 768$ numbers. A linear layer turns them into a handier vector, for example of 384 numbers: this is the **token**. From here on a photo is a "sentence" of 196 words.

### Saying where each piece is

Attention compares the **contents** of the tokens and does not know in which order they arrived. For a photo this is serious: an eye above the mouth is a face, below it is something else.

The remedy is to add to each token a vector that represents its **position**. There is one for each square of the grid, and the network learns them during training like all the other weights.

### The complete path

![ViT-Small, from the photo to the answer](figures/pipeline.en.svg)

*Under each step, how many vectors there are and how long they are.*

The blocks are those of transformers: attention, then a small network applied to each token, with the ResNet shortcut around both. There is one difference from a model that writes text: **there is no mask**. That one cannot look at future words. A photo is already all there, so each patch sees all the others.

At the end a few lines are enough: you average the 196 vectors and a linear layer gives the answer. Many ViTs use, instead of the average, one extra token, the **class token**, which collects information from the others.

### What changes compared with a CNN

![What the orange point can look at, in a single step](figures/sight.en.svg)

*A CNN widens its view layer after layer, a ViT sees everything from the first one.*

| | CNN | ViT |
|---|---|---|
| What it knows before starting | Nearby pixels matter, and a shape is the same everywhere | Almost nothing |
| With little data | Does well | Does badly |
| With a great deal of data | Does very well | Often does better |
| Cost when the photo grows | Proportional to the pixels | Grows with the square of the tokens |
| Joining it with text | Awkward | Natural |

The first row explains all the others. A convolution already has two truths about photos inside. The ViT must discover them by looking at examples: with few it cannot, with millions it also learns things that convolution would not allow.

### What happens inside a block

Follow a single patch, for example a petal at the top left. In attention it compares its token with the other 195 and gives each a weight: high for the other petals, low for the background. Then it updates itself with the weighted average of what it saw. Now it is no longer "an orange patch", it is "an orange patch surrounded by others like it".

The small network that follows works on each token alone, without looking at the others, and processes what it has gathered. Attention to **exchange** information, network to **think it over**: twelve blocks means repeating these two gestures twelve times.

Everything happens in several parallel copies, the **heads**. In a ViT-Small there are 6, and each can specialise: one follows similar colours, another the patch next door, another the outline. Nobody decides the roles, they emerge from training.

In the names of the models you find two pieces of information. The letter is the size (Tiny, Small, Base, Large), the number is the side of the patch. **ViT-B/16** is a Base with patches of 16 pixels, **ViT-L/14** a Large with patches of 14. For the same letter, a smaller number means more tokens, more detail and more computation.

### What it costs

Each token is compared with all the others. With $N$ tokens that is $N^2$ comparisons. If you double the side of the photo the tokens become 4 times as many, and the comparisons 16 times.

![Doubling the side means sixteen times the comparisons](figures/cost.en.svg)

*Smaller patches cost as much as a larger photo.*

## Build it

### Step 1: cutting

`reshape` divides rows and columns into groups of `p` pixels, `permute` brings together the pixels of the same patch, and the second `reshape` lines them up. We try it on the flower.

```python
import numpy as np
import torch
from sklearn.datasets import load_digits, load_sample_image
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

def cut(x, p):
    """(photos, channels, height, width) -> (photos, patches, numbers in a patch)"""
    b, c, h, w = x.shape
    x = x.reshape(b, c, h // p, p, w // p, p)                    # rows and columns of patches
    return x.permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * p * p)

photo = torch.tensor(load_sample_image("flower.jpg")[:384, 130:514] / 255).float()
photo = F.interpolate(photo.permute(2, 0, 1)[None], size=(224, 224), mode="area")
patches = cut(photo, 16)
print("photo:", tuple(photo.shape), "-> patches:", tuple(patches.shape))
print("first patch, average colour:", (patches[0, 0].view(3, -1).mean(1) * 255).int().tolist())
```
```text
photo: (1, 3, 224, 224) -> patches: (1, 196, 768)
first patch, average colour: [7, 34, 26]
```

### Step 2: the network

A complete ViT in thirty lines. `need_weights=False` tells PyTorch that we do not need the attention scores, so it can use a faster version.

```python
class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.look = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.think = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        q = self.n1(x)
        x = x + self.look(q, q, q, need_weights=False)[0]        # no mask: everyone sees everyone
        return x + self.think(self.n2(x))

class ViT(nn.Module):
    def __init__(self, size=8, patch=2, channels=1, dim=64, depth=3, heads=4, classes=10,
                 places=True):
        super().__init__()
        self.patch, self.n = patch, (size // patch) ** 2
        self.enter = nn.Linear(channels * patch * patch, dim)    # a patch becomes a token
        self.places = nn.Parameter(torch.randn(1, self.n, dim) * 0.02) if places else 0
        self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))

    def forward(self, x, order=None):
        t = cut(x, self.patch)
        if order is not None: t = t[:, order]                    # shuffle the pieces, as a test
        return self.out(self.blocks(self.enter(t) + self.places).mean(1))

net = ViT()
print("patches of a digit:", net.n, "| answer:", tuple(net(torch.zeros(1, 1, 8, 8)).shape))
big = ViT(224, 16, 3, dim=384, depth=12, heads=6, classes=1000)
weights = sum(p.numel() for p in big.parameters())
print(f"ViT-Small for 224 x 224 photos: {weights / 1e6:.1f} million weights")
```
```text
patches of a digit: 16 | answer: (1, 10)
ViT-Small for 224 x 224 photos: 22.0 million weights
```

With the same bricks, only larger, you get the real ViT-Small: 22 million weights.

### Step 3: are positions really needed?

We train two ViTs on the 8 × 8 digits, one with positions and one without. Then we test them with the patches **shuffled**.

```python
digits = load_digits()
X, y = torch.tensor(digits.images / 16).float()[:, None], torch.tensor(digits.target)
mix = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
train, test = mix[:1400], mix[1400:]

def fit(net, idx, steps=600):
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)     # with warm-up
    for _ in range(steps):
        i = idx[torch.randint(len(idx), (64,))]
        loss = F.cross_entropy(net(X[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step(); plan.step()
    return net.eval()

@torch.no_grad()
def accuracy(net, **kw): return (net(X[test], **kw).argmax(1) == y[test]).float().mean()

order = torch.randperm(16)
nets = {}
for places in (True, False):
    torch.manual_seed(1)
    net = nets[places] = fit(ViT(places=places), train)
    print(f"positions {places!s:<5} accuracy {accuracy(net):.1%}",
          f"| with shuffled patches {accuracy(net, order=order):.1%}")
```
```text
positions True  accuracy 96.7% | with shuffled patches 33.5%
positions False accuracy 77.8% | with shuffled patches 77.8%
```

![Without positions, shuffling changes nothing: it never knew the order](figures/shuffle.en.svg)

*The shuffled digit is unreadable for you too.*

The second model gets 77.8% in both cases, identical to the decimal. To it the photo is a bag of pieces. That it reaches almost 78% is food for thought: often the pieces are enough to guess.

### Step 4: hunger for data

Same number of steps, same dataset, fewer and fewer photos.

```python
def cnn():
    layer = lambda a, b: [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU()]
    return nn.Sequential(*layer(1, 32), *layer(32, 64), nn.MaxPool2d(2), *layer(64, 96),
                         nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(384, 10))

size = lambda net: sum(p.numel() for p in net.parameters())
print(f"weights: ViT {size(ViT()):,}, CNN {size(cnn()):,}")
curve = {}
for n in (50, 200, 1400):
    row = []
    for make in (ViT, cnn):
        got = []
        for seed in range(2):
            torch.manual_seed(seed)
            some = train[torch.randperm(len(train))[:n]]
            got.append(accuracy(fit(make(), some, 300)).item())
        row.append(np.mean(got))
    curve[n] = row
    print(f"{n:>5} photos: ViT {row[0]:.1%} | CNN {row[1]:.1%}")
```
```text
weights: ViT 152,074, CNN 78,442
   50 photos: ViT 45.2% | CNN 88.9%
  200 photos: ViT 82.2% | CNN 97.9%
 1400 photos: ViT 93.8% | CNN 99.4%
```

![With few photos the CNN is far ahead](figures/data.en.svg)

*The distance shrinks with data. With millions of photos it vanishes or reverses.*

The CNN has half the weights and always wins. With 50 photos the gap is more than 40 points, with 1,400 about 6. The original ViT paper tells the same story on a large scale: with a million images it stayed behind the ResNets, with 300 million it overtook them.

### Step 5: counting the comparisons

```python
for side, p in ((224, 16), (448, 16), (896, 16), (224, 8)):
    n = (side // p) ** 2
    print(f"photo {side}, patch {p:>2}: {n:>5,} tokens, {n * n / 1e6:>5.2f} million comparisons")
```
```text
photo 224, patch 16:   196 tokens,  0.04 million comparisons
photo 448, patch 16:   784 tokens,  0.61 million comparisons
photo 896, patch 16: 3,136 tokens,  9.83 million comparisons
photo 224, patch  8:   784 tokens,  0.61 million comparisons
```

### Step 6: changing resolution

The ViT learned 16 positions, on a 4 × 4 grid. If you give it larger digits the tokens are 36: which positions does it use? You take the grid and **stretch** it to 6 × 6, as if it were a small image.

```python
net = nets[True]
larger = F.interpolate(X[test], scale_factor=1.5, mode="bilinear")               # 12 x 12 digits
grid = net.places.detach().reshape(1, 4, 4, -1).permute(0, 3, 1, 2)
stretched = F.interpolate(grid, size=(6, 6), mode="bicubic").permute(0, 2, 3, 1).reshape(1, 36, -1)
wrong = torch.cat([net.places.detach(), torch.zeros(1, 20, 64)], 1)              # just add zeros

@torch.no_grad()
def with_places(places):
    t = net.enter(cut(larger, 2)) + places
    return (net.out(net.blocks(t).mean(1)).argmax(1) == y[test]).float().mean()

print(f"larger digits, 36 tokens: positions stretched {with_places(stretched):.1%}",
      f"| padded with zeros {with_places(wrong):.1%}")
```
```text
larger digits, 36 tokens: positions stretched 66.8% | padded with zeros 10.1%
```

With the stretched positions the model still recognises 67% of larger digits, which it had never seen. If you add zeros at the end it guesses at random. To recover the rest a short fine-tuning at the new resolution is usually enough.

Run it: `python learn.py run 32`.

## In production

### Never start from scratch

You saw what happens with few photos. A ViT is used **already trained**, and it makes sense to choose the right one:

| Backbone | Trained | Good for |
|---|---|---|
| ViT with labels | To recognise the ImageNet classes | Classifying common photos |
| CLIP, SigLIP | To match photos and captions | Search, new classes, joining with text |
| DINOv2, DINOv3 | Without labels | Segmentation, comparisons, unusual photos |

```python
import timm

model = timm.create_model("vit_small_patch16_224.augreg_in21k", pretrained=True,
                          num_classes=5, img_size=336)     # timm stretches the positions
```

For training the rules of transfer learning apply, with two extra precautions: a low learning rate, often around $10^{-5}$ on the backbone, and always a few hundred steps of **warm-up**. Transformers start worse than CNNs if the first step is too long.

### CNN or ViT?

Decide with three questions.

1. **How many photos do you have, and which backbone is there?** If you find a suitable one already trained, the ViT is an excellent choice. If you must start from scratch, use a CNN.
2. **Where will it run?** On a phone or a camera CNNs are often faster for the same precision, because chips are optimised for convolutions. Measure on the real device.
3. **How small are the objects?** You need large photos, and there the cost of attention explodes.

### The middle ways

- **Swin** limits attention to local windows, which shift from one block to the next. The cost becomes proportional to the pixels again and you get maps at several scales, handy for detection and segmentation.
- **Hybrid networks**: convolutions at the beginning, when the map is large, attention at the end, when it is small.
- **ConvNeXt**: a CNN redone with the training recipes of transformers. It does almost as well, a sign that a good part of the advantage came from training and not from attention.

### Using the single tokens

The final average is for classifying. But each token describes **its own area** of the photo, and for many jobs that is exactly what matters. If you remove the last piece of the network you are left with a 14 × 14 grid of vectors, and with it you can:

- add a small decoder and do segmentation;
- compare the patches of two photos and find the same points;
- look for the patch most different from the others, that is a possible defect.

This is why a single frozen ViT can serve five different products.

### The strange tokens

In large ViTs some background patches, a piece of sky for example, collect a great deal of attention for no apparent reason. The network uses them as scrap paper. Adding 4 empty tokens made for the purpose, the **registers**, solves the problem and cleans the maps. DINOv3 uses them.

## Where it breaks

- **Details smaller than a patch.** A 3-pixel scratch in a patch of 16 gets mixed with 253 other pixels in the very first layer. Enlarge the photo or use patches of 8.
- **A side not divisible by the patch.** 230 pixels do not divide by 16. Many libraries cut off the rest without warning.
- **No warm-up.** The loss explodes in the first steps or stays still. Check it before blaming the data.
- **Wrong normalisation.** CLIP, DINO and the ImageNet ViTs use different averages. Always take the model's own.
- **Attention maps as an explanation.** They show where the information comes from, not why the answer is that one. Nice to look at, easy to misunderstand.
- **Unfair comparisons.** An already trained ViT beats a CNN from scratch, but it is the pre-training that wins, not the architecture.

## Key terms

| Term | What it means |
|---|---|
| ViT | A transformer that receives pieces of an image instead of words |
| Patch | A small square of the photo, usually 16 × 16 pixels |
| Token | The vector that represents a patch |
| Positional embedding | The vector that says where the patch is |
| Class token | An extra token that collects the summary of the photo |
| Inductive bias | What an architecture takes for granted before seeing the data |
| Warm-up | Starting with a small learning rate and raising it in the first steps |
| Swin | A ViT with attention limited to local windows |
| Register | Empty tokens that the network uses as scrap paper |

## Exercise: Cut a photo into patches and rebuild it

A vision transformer reads a photo as a row of small squares. Write the operations that make it possible, including the one you need when you want to use larger photos than those of training.

- **`patchify`** cuts a group of photos into patches, in reading order: from left to right, then the row below. *Hint: with `reshape` split height and width into (how many patches, side of the patch), with `permute` bring the right dimensions together, then another `reshape`.*
- **`unpatchify`** goes the other way. *Hint: the same steps, in reverse. If `unpatchify(patchify(x))` gives back `x`, you are done.*
- **`resize_positions`** adapts the position vectors to a new grid. Treat them as a small image to resize. The first one, the class token, has no position and is copied as it is. *Hint: `F.interpolate` wants the channels before height and width.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 32
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A 384 × 384 photo with patches of 16: how many tokens? And how many comparisons in each layer? *Hint: first the patches per side, then the square, then the square again.*
2. **Larger patches.** Try `patch=4` on the digits. How many tokens are left, and how does the result change? *Hint: each patch is now a quarter of the digit.*
3. **Looking at positions.** Take `nets[True].places` and compute the cosine between position 5 and all the others. Are neighbours more alike? *Hint: put the 16 results back into a 4 × 4 table.*
4. **Helping the ViT.** Add data augmentation, with one-pixel shifts, and redo step 4 with 200 photos. How much does it recover? *Hint: `torch.roll` moves rows or columns.*

**Done when** you have compared an already trained ViT-S and ResNet-50 on your dataset with 1%, 10% and 100% of the data, and measured the speed of both on the machine where they will run.

## Check your understanding

**1. A 224 × 224 photo is cut into patches of 16. How many tokens does it become?**

- **A.** 196
- **B.** 224
- **C.** 3,136

<details>
<summary>Answer</summary>

**A.** 224 / 16 = 14 patches per side, and 14 × 14 = 196.

</details>

**2. You shuffle the patches of a photo and a ViT without positions gives the same answer. Why?**

- **A.** It learned to put them back in order
- **B.** To it the patches were already a heap without order
- **C.** The patches all look alike

<details>
<summary>Answer</summary>

**B.** Attention compares contents, not places. If order matters you must add it to the tokens.

</details>

**3. Why does the CNN clearly beat the ViT with 50 photos?**

- **A.** Because it has more weights
- **B.** Because it uses a GPU
- **C.** Because it already knows that nearby pixels should be looked at together; the ViT must discover it from the data

<details>
<summary>Answer</summary>

**C.** It is knowledge written into the architecture. With millions of photos the advantage disappears.

</details>

**4. You double the side of the photo, from 224 to 448. How much do the comparisons in attention grow?**

- **A.** 2 times
- **B.** 16 times
- **C.** 4 times

<details>
<summary>Answer</summary>

**B.** The tokens become 4 times as many, and comparisons grow with their square: 4 × 4 = 16.

</details>

**5. You have a ViT trained at 224 pixels and want to use it at 336. What must be adapted?**

- **A.** The positions, stretching them over the new grid
- **B.** All the attention weights
- **C.** Nothing

<details>
<summary>Answer</summary>

**A.** Attention works with any number of tokens. The learned positions, instead, are one per patch, so they must be interpolated.

</details>

## Go deeper

- [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- [Swin Transformer](https://arxiv.org/abs/2103.14030)
- [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588)

---

[← 31. Attention: how words influence each other](../31-attention/README.md) &nbsp;·&nbsp; [33. CLIP: recognising what you can describe →](../33-clip-open-vocabulary/README.md)
