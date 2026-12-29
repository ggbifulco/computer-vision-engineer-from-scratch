[Computer Vision Engineer from scratch](../../../README.md) / [Classifying images](../README.md)

# Transfer learning: starting from a network that already knows how to look

You have ten photos for each part to recognise and a network from scratch is wrong one time in four. You reuse a network trained on other images and reach 98%, without collecting anything.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 130 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/20-transfer-learning/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/transfer-learning)

## Why you need it

A company makes metal parts. From Monday three new ones arrive on the belt, and a camera has to tell them apart. You have ten photos for each: thirty in all.

![What the network has already seen, and what it has to learn](figures/parts.en.svg)

*On the left the old parts, with thousands of photos. On the right the new ones.*

You train a network from scratch on those thirty photos and get 75% right answers. One part in four ends up in the wrong box.

But think of how a person learns. Someone who has worked at that belt for years recognises a new part after seeing it twice. They do not start from zero: they already know what an edge is, a corner, a slanted line, and that the stains on the belt do not matter.

**Transfer learning** does the same. You take a network that has already learned to look on many other images, and teach it only what it is missing. In this lesson, with the same thirty photos, you go from 75% to 98%.

It is how almost every computer vision project is born. Hardly anyone trains a network from scratch.

## How it works

### What gets transferred

An image network splits into two pieces:

- the **backbone** turns the photo into a vector, that is a list of numbers describing it. Those numbers are called **features**;
- the **head** looks at the vector and chooses the answer. Often it is a single linear layer.

In the first layers the backbone looks for edges, in later ones for shapes, then for parts of objects. The edges of a dog and those of a weld are made in the same way, so most of the work can be reused. Not the head: it is tailored to the old answers, and gets thrown away.

We call **pre-training** the first training, the large one done by others. The one on your data, if it touches the backbone too, is called **fine-tuning**.

### Looking through its eyes

To see whether a backbone is suitable, it is enough to give it the new photos and see where the vectors end up. Below we reduced them to two numbers with PCA, the technique you saw with linear algebra.

![The new parts, as the two networks see them: each point is a photo](figures/vectors.en.svg)

*Each colour is a part. The network on the right has never seen any of the three.*

On the left the colours are mixed up. On the right they separate almost by themselves: the network learned to look at lines and corners on other parts, and that is enough. At that point only a few border lines are needed to tell them apart, and a few photos suffice to draw them.

### Three levels

![Three levels: what stays still and what gets trained](figures/levels.en.svg)

*The further down you go, the more things move: it takes more time and more data.*

1. **Frozen features.** The backbone does not change. You turn all the photos into vectors **just once** and train the head on those. It takes seconds, even without a GPU.
2. **Last stages.** You unlock the final part, the one most tied to the old problem.
3. **Whole network.** Every weight is updated, but slowly.

That "slowly" matters. The weights of the backbone are already near a good solution, while the head starts from random numbers. So two different speeds:

$$\text{lr}_{\text{backbone}} = \frac{\text{lr}_{\text{head}}}{10} \quad \text{roughly, down to } \frac{1}{100}$$

There is also an order to respect: **first the head, then the rest**. At the beginning the head makes random mistakes, and the gradients it sends back are large and meaningless. If the backbone listens to them, it ruins what it knew.

### How to choose

![Where to start, for how many photos you have and how different they are](figures/decide.en.svg)

*"Similar" means similar to the images of the pre-training, usually everyday photographs.*

There are two questions: how many photos you have, and how different they are from those of the pre-training. The hard case is at the top right: few and very different images, such as ultrasound or thermal ones. There it often pays to look for a model already trained on images closer to yours.

In any case **start from level 1**. It costs little and gives you a number to beat. If fine-tuning does not beat it, you do not need it.

### Shortcuts

There is a danger that grows precisely when data is scarce. If something easy always goes with the right answer, the network learns that.

![If the light always goes with the answer, the network learns the light](figures/trap.en.svg)

*Nobody did it on purpose: the Xs were photographed near the window.*

It is called **shortcut learning** (not to be confused with the shortcut of ResNets, which is a good thing). Wolves recognised by the snow in the background, diseases recognised by the type of machine that took the X-ray: there are many real cases. The trouble is that a test collected in the same way contains the same shortcut, and gives you a top mark.

## Build it

### Step 1: old parts and new parts

To avoid downloading anything we do the pre-training at home. `part` draws a part with random position, size and light, on a belt full of noise. Seven shapes for the pre-training, three new ones for our problem.

```python
import copy, time, torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

SIZE = 24
yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
KNOWN = ["square", "disc", "bar -", "bar |", "bar \\", "ring", "half"]
NEW = ["plus", "cross", "corner"]

def part(kind, light=None):
    """A metal part seen from above: any place, size and light, on a noisy belt"""
    r = torch.randint(5, 8, ()).item()
    cy, cx = torch.randint(r, SIZE - r, (2,)).tolist()
    dy, dx = yy - cy, xx - cx
    box, far = (dy.abs() < r) & (dx.abs() < r), dy ** 2 + dx ** 2
    flat, tall = dy.abs() < 2, dx.abs() < 2
    down, up = (dy - dx).abs() < 2, (dy + dx).abs() < 2
    shape = {"square": box, "disc": far < r * r, "bar -": box & flat, "bar |": box & tall,
             "bar \\": box & down, "ring": (far < r * r) & (far > (r - 2) ** 2),
             "half": box & (dy > 0), "plus": box & (flat | tall), "cross": box & (down | up),
             "corner": box & (dy > dx)}[kind]
    light = 0.8 + 0.4 * torch.rand(()) if light is None else light
    return (torch.randn(SIZE, SIZE) * 0.5 + shape * light)[None]

def album(kinds, each):
    x = torch.stack([part(k) for k in kinds for _ in range(each)])
    return x, torch.arange(len(kinds)).repeat_interleave(each)

X_known, y_known = album(KNOWN, 500)                             # many photos of old parts
X_test, y_test = album(NEW, 300)                                 # the parts we care about
print("old parts:", len(X_known), "photos | new parts:", 3 * 10, "photos to learn from")
```
```text
old parts: 3500 photos | new parts: 30 photos to learn from
```

### Step 2: the pre-training

`backbone` returns 64 numbers per photo. On top we put a head with 7 answers and train everything on the 3,500 photos. Then we keep only `big[0]`, the backbone. In a real project somebody else has already done this step, with millions of photos and many GPUs.

```python
def step(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())

def backbone():
    """Photo in, 64 numbers out"""
    return nn.Sequential(step(1, 16), nn.MaxPool2d(2), step(16, 32), nn.MaxPool2d(2),
                         step(32, 64), nn.AdaptiveMaxPool2d(1), nn.Flatten())

def fit(net, X, y, groups, steps):
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    for _ in range(steps):
        i = torch.randint(0, len(X), (min(64, len(X)),))
        loss = F.cross_entropy(net(X[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def accuracy(net, X, y):
    return (net(X).argmax(1) == y).float().mean().item()

big = nn.Sequential(backbone(), nn.Linear(64, 7))
fit(big, X_known, y_known, [{"params": big.parameters(), "lr": 3e-3}], 900)
pretrained = big[0]
print(f"on the old parts: {accuracy(big, *album(KNOWN, 100)):.1%}")
```
```text
on the old parts: 99.6%
```

### Step 3: from scratch, with ten photos

The yardstick. Since with ten photos you can be lucky, `average` repeats everything five times with different photos and also shows the worst and best cases.

```python
def few(each, seed):
    torch.manual_seed(seed)
    return album(NEW, each)

def from_scratch(X, y, steps=200):
    net = nn.Sequential(backbone(), nn.Linear(64, 3))
    return fit(net, X, y, [{"params": net.parameters(), "lr": 3e-3}], steps)

def average(method, each=10, runs=5):
    """Five draws of the few photos: one alone could be lucky"""
    marks = [accuracy(method(*few(each, seed)), X_test, y_test) for seed in range(runs)]
    return f"{sum(marks) / runs:.1%} (from {min(marks):.0%} to {max(marks):.0%})"

print("from scratch:", average(from_scratch))
```
```text
from scratch: 75.0% (from 72% to 76%)
```

### Step 4: frozen features

The backbone goes over the photos just once. From there on we work on a table of 30 rows and 64 columns.

```python
def frozen_features(X, y, steps=300):
    """The backbone only translates photos into numbers; we train one linear layer"""
    with torch.no_grad():
        vectors = pretrained(X)                                  # once, not at every step
    head = nn.Linear(64, 3)
    fit(head, vectors, y, [{"params": head.parameters(), "lr": 1e-2}], steps)
    return nn.Sequential(pretrained, head).eval()

X_few, y_few = few(10, 0)
print("shape of the vectors:", tuple(pretrained(X_few).shape))
print("frozen features:", average(frozen_features))
```
```text
shape of the vectors: (30, 64)
frozen features: 96.2% (from 95% to 97%)
```

From 75% to 96%, training 195 numbers: 64 weights for each of the three answers, plus three biases. Look at the range in brackets too: it is narrow, so the result depends little on which photos you happened to get.

### Step 5: fine-tuning, at two speeds

We start from the head already trained and free the backbone too. First slowly, then, to see what happens, a hundred times faster.

```python
def fine_tuned(X, y, slow=3e-4, steps=200):
    """Start from the frozen version, then let the backbone move too, but slowly"""
    head = copy.deepcopy(frozen_features(X, y)[1])
    net = nn.Sequential(copy.deepcopy(pretrained), head)
    return fit(net.train(), X, y, [{"params": net[0].parameters(), "lr": slow},
                                   {"params": head.parameters(), "lr": 3e-3}], steps)

print("fine-tuned, backbone at 0.0003:", average(fine_tuned))
print("fine-tuned, backbone at 0.03:  ", average(lambda X, y: fine_tuned(X, y, slow=3e-2)))
```
```text
fine-tuned, backbone at 0.0003: 98.1% (from 98% to 98%)
fine-tuned, backbone at 0.03:   94.1% (from 91% to 97%)
```

Slowly it gains another two points. Fast it loses two compared with the frozen features: we paid more to get less. It is the most common beginner's mistake, because using a single learning rate for everything seems natural.

### Step 6: how many photos are needed?

The same race with 3, 10, 30 and 100 photos per part. It is a chart worth making in real projects too, before asking anyone to collect more photos.

```python
print("photos per part    from scratch   frozen features   fine-tuned")
for each in (3, 10, 30, 100):
    methods = (from_scratch, frozen_features, fine_tuned)
    marks = [average(m, each, runs=2).split()[0] for m in methods]
    print(f"{each:>15} {marks[0]:>15} {marks[1]:>17} {marks[2]:>12}")
```
```text
photos per part    from scratch   frozen features   fine-tuned
              3           56.7%             94.5%        95.9%
             10           74.0%             96.6%        98.1%
             30           94.9%             97.4%        99.0%
            100           97.8%             98.0%        99.2%
```

![Right answers on the new parts, for how many photos you have](figures/curve.en.svg)

*The advantage is huge with few photos, and disappears when there are many.*

With **three** photos per part the pre-trained network does better than the one from scratch with thirty. With a hundred photos the two roads arrive almost at the same point. Transfer learning does not make the network cleverer: it saves it the photos it would need to learn the basics.

### Step 7: frozen, but not quite

We set `requires_grad = False` on everything and let some dark photos go by, with no optimizer.

```python
net = copy.deepcopy(big)
for p in net.parameters():
    p.requires_grad = False                                      # "frozen"...
before = accuracy(net.eval(), X_known, y_known)
net.train()                                                      # ...but still in training mode
with torch.no_grad():
    for _ in range(100):
        net(X_test[torch.randint(0, 900, (64,))] * 0.1)          # dark photos go by
print(f"same weights: {before:.1%} before, {accuracy(net.eval(), X_known, y_known):.1%} after")
```
```text
same weights: 100.0% before, 96.9% after
```

The weights are identical, but the model got three points worse. Batch norm was in training mode and updated its averages with the dark photos. To really freeze you need both things: `requires_grad = False` **and** `eval()`.

### Step 8: the shortcut

Two parts, sixty photos. All the Xs were taken in stronger light. We try the model on a test collected in the same way and on one where the light is random.

```python
def shortcut_album(each, linked):
    """Photos of two parts; if `linked`, all the crosses were taken in stronger light"""
    x, y = [], []
    for k, name in enumerate(("plus", "cross")):
        for _ in range(each):
            strong = k == 1 if linked else torch.rand(()) < 0.5
            x.append(part(name, light=1.0) + (0.5 if strong else 0.0))
            y.append(k)
    return torch.stack(x), torch.tensor(y)

torch.manual_seed(0)
model = frozen_features(*shortcut_album(30, linked=True))
print(f"test taken like the training: {accuracy(model, *shortcut_album(200, linked=True)):.1%}")
print(f"light no longer linked to it: {accuracy(model, *shortcut_album(200, linked=False)):.1%}")
```
```text
test taken like the training: 100.0%
light no longer linked to it: 63.5%
```

100% and 63.5%. The same model. No metric computed on the first test could have warned you: you needed a test in which the two things, shape and light, were **separated**.

Run it: `python learn.py run 20`.

## In production

### In practice, with timm

```python
import timm, torch
from sklearn.linear_model import LogisticRegression

backbone = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0).eval()
config = timm.data.resolve_model_data_config(backbone)
prepare = timm.data.create_transform(**config, is_training=False)

with torch.inference_mode():
    vectors = torch.cat([backbone(prepare(photo)[None]) for photo in photos]).numpy()
head = LogisticRegression(C=1.0, max_iter=1000).fit(vectors, labels)
```

`num_classes=0` removes the head and returns the vector. `create_transform` applies the preprocessing the model was trained with: using another one is a silent way of losing many points.

For level 3, two groups in the optimizer are enough:

```python
head_parameters = list(model.get_classifier().parameters())
known = {id(p) for p in head_parameters}
optimizer = torch.optim.AdamW([
    {"params": [p for p in model.parameters() if id(p) not in known], "lr": 1e-5},
    {"params": head_parameters, "lr": 1e-3},
], weight_decay=0.05)
```

### Which pre-training

| Type | Example | When to choose it |
|---|---|---|
| **Supervised** | ResNet or ConvNeXt on ImageNet | A solid, light starting point |
| **Self-supervised** | DINOv2, DINOv3 | Very strong frozen features, also for finding and outlining objects |
| **Images and text** | CLIP, SigLIP | You want to search with words, or have very few examples |
| **From the same field** | Models for medical or satellite images | Your images do not look like photographs |

You will build the middle two types in module 5.

Always check the **licence of the weights**, which can differ from that of the code: some models cannot be used in commercial products.

### A work plan

1. **One afternoon.** Take two or three different backbones, extract the vectors and train a linear classifier on each. Keep the best: it is your starting point.
2. **The day after.** Look at the photos it got wrong. If labels are wrong or a condition is missing, fix the data. It almost always pays more than the next step.
3. **Only then, fine-tuning.** First the last stages, then the whole network, with data augmentation and stopping when validation no longer improves.
4. **At the end, the bill.** A larger backbone may be worth one more point and cost four times as much in production, for every photo. Decide with both numbers in front of you.

Frozen features also have a practical advantage: if you have five problems on the same photos, the backbone runs **just once** and the five heads cost almost nothing.

### How not to be fooled

- **Split by object, not by photo.** If you have five shots of each part, they must all be on the same side. Otherwise the model recognises that part, not that type of part.
- **Look at where it looks.** Cover one area of the photo at a time with a grey square and watch when the answer changes. If it changes when you cover the background, you have a shortcut.
- **Measure over several splits.** With 20 test photos, a single one is worth 5 points.
- **Prepare awkward photos**: Xs in the dark and pluses in the light, the defect photographed by day, the animal on another background.

## Where it breaks

- **Different preprocessing.** Colours in another order or wrong normalisation, and the features lose their meaning. The model gives no error, it just answers badly.
- **A single, high learning rate.** In a few dozen steps it wipes out what the pre-training had built.
- **Forgetting batch norm.** A "frozen" backbone in training mode keeps changing.
- **Resolution too low.** A scratch 3 pixels wide in a 4000 × 3000 photo disappears when you shrink it to 224. Better to crop the right area than to change model.
- **Trusting famous datasets.** If your test is made of public images, the model may have already seen them in pre-training.
- **Skipping level 1.** Without that number you do not know whether weeks of fine-tuning were any use.

## Key terms

| Term | What it means |
|---|---|
| Transfer learning | Reusing what a network learned on other data |
| Pre-training | The first training, large and general |
| Fine-tuning | Continuing the training on your own data, touching the backbone |
| Backbone | The part that turns the photo into a vector |
| Head | The last piece, which chooses the answer from the vector |
| Features | The numbers that describe the photo |
| Freezing | Preventing a part of the network from changing, batch norm included |
| Linear probe | A linear classifier on top of frozen features |
| Shortcut learning | Learning something easy that goes with the answer, instead of the answer |

## Exercise: A different speed for each part of the network

The first layers already recognise edges and must change very little. The head knows nothing yet and has to run. Set up the optimizer accordingly, and freeze the backbone for real.

- **`parameter_groups`** gives each stage its own learning rate, lower and lower towards the input. *Hint: the last one has `lr`, the one before `lr * decay`, the one before that `lr * decay**2`. Biases and normalisations, which have a single dimension, go without weight decay.*
- **`Frozen`** wraps a backbone so that nothing can change it. *Hint: whoever uses the model will call `.train()` on everything; your job is to put the backbone back in `eval()` each time.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 20
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **How many numbers?** A backbone returns 384 values and you have 12 classes. How many parameters does the head have? *Hint: weights plus biases.*
2. **Only the last stage.** Write the level 2 version: freeze the first two `step`s and train the third and the head. Where does it land among the others? *Hint: `net[0][4]` is the last `step`; remember the batch norm of the others.*
3. **The wrong pre-training.** Redo the pre-training with a single shape and many different lights (guess whether it is bright or dark). How much does it help on the new parts? *Hint: use `light` to create the labels.*
4. **Breaking the shortcut.** In step 8 add a random light to the training photos. How much do you recover on the second test? *Hint: it is the data augmentation of the previous lesson.*

**Done when** you have photographed three categories of your choice with your phone, 30 photos each, compared frozen features and fine-tuning over five splits, and tried to fool the model by changing the background.

## Check your understanding

**1. Why does a network trained on other images help to recognise your parts?**

- **A.** Because edges, lines and shapes are useful for new objects too
- **B.** Because it had already seen your parts
- **C.** Because it has fewer weights

<details>
<summary>Answer</summary>

**A.** The first layers learn general things. What changes from one problem to another is mostly the last piece.

</details>

**2. You have 20 photos per class, similar to those of the pre-training. Where do you start?**

- **A.** You retrain the whole network with a high learning rate
- **B.** Frozen features and a linear classifier
- **C.** A new network, from scratch

<details>
<summary>Answer</summary>

**B.** It is fast, copes with little data and gives you a number to beat before trying anything else.

</details>

**3. In fine-tuning, why does the backbone have a lower learning rate than the head?**

- **A.** Because it has more layers
- **B.** To save memory
- **C.** Because it already holds good weights, and large steps would ruin them

<details>
<summary>Answer</summary>

**C.** The head starts from random numbers and must move a lot. The backbone only needs touching up.

</details>

**4. You set `requires_grad = False` on the whole backbone, but its result still changes. Why?**

- **A.** The optimizer ignores that setting
- **B.** Batch norm keeps updating its averages as long as it is in training mode
- **C.** Weights wear out with use

<details>
<summary>Answer</summary>

**B.** Running averages are not parameters and have no gradients. To stop them you need `eval()`.

</details>

**5. 100% accuracy on the test, 63% in the factory. The photos of the faulty parts had all been taken in the evening. What happened?**

- **A.** The model learned to recognise the light, not the defect
- **B.** The test was too large
- **C.** The pre-training was old

<details>
<summary>Answer</summary>

**A.** If something easy always goes with the answer, the model uses that. And a test collected in the same way does not notice.

</details>

## Go deeper

- [timm: PyTorch Image Models](https://huggingface.co/docs/timm)
- [CS231n: Transfer Learning](https://cs231n.github.io/transfer-learning/)
- [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)

---

[← 19. Data augmentation: teaching what does not matter](../19-image-augmentation/README.md) &nbsp;·&nbsp; [21. Splitting data and avoiding leakage →](../21-data-splits-leakage/README.md)
