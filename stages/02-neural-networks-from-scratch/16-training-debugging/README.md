[Computer Vision Engineer from scratch](../../../README.md) / [Neural networks from scratch](../README.md)

# The network does not learn: how to find the problem

Neural networks break silently: no error, just a mediocre model. You learn six checks to run always in the same order, and test them on five faulty networks.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 135 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/16-training-debugging/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/training-debugging)

## Why you need it

You forget a bracket and Python stops, pointing at the line. You get something wrong in a neural network and **nothing happens**. Training starts, the loss goes down a little, in the end you have a model that is right 7 times out of 10. And you think: "Maybe it needs more data".

Maybe. Or the labels are off by one row, the normalisation differs between training and validation, a layer receives no correction at all. The network is so good at adapting that it learns something *despite* the flaw, and so it hides it.

Those with little experience change things at random: another optimizer, more layers, a different learning rate. It can go on for weeks. Those with experience always follow the same list, from the cheapest check to the most expensive one, and stop at the first that fails.

In this lesson you will build that list. We will use real handwritten digits, and networks broken on purpose. You will learn:

- to know what the loss should be **before** starting;
- to use eight examples to find a flaw in a few seconds;
- to read the gradients layer by layer;
- to tell from the curves whether you need more data or a larger network.

## How it works

### The list, from the cheapest check

![The six checks in order](figures/ladder.en.svg)

*The first four take a few minutes. Start a long training run only when they all pass.*

### 1. Look at the data as the network sees them

Not the original file: what reaches the first layer, **after** the cropping, the normalisation and all the rest. With its label next to it.

![Ten digits as the network sees them](figures/digits.en.svg)

*If under the picture of a 6 it said 2, you would see it in a second. No metric would tell you.*

Look at at least twenty examples taken at random. Check the smallest and largest value too, and how many examples each class has. Many of the problems met in practice end here.

### 2. The first loss has an expected value

A newborn network knows nothing, so it should give the same probability to all $K$ classes. Cross-entropy is minus the logarithm of the probability given to the right answer:

$$
L_0 = -\ln\frac{1}{K} = \ln K
$$

With 10 classes $\ln 10 \approx 2.30$, with 2 classes 0.69, with 1,000 classes 6.91. If the first value is much **higher**, the network starts out already sure of wrong answers: usually the initial weights or the input data are too large. If it is much **lower**, something strange is going on: maybe the answer ended up among the inputs.

### 3. Memorising eight examples

Take a single tiny batch and train the network only on that, without dropout or other restraints. The loss must drop almost to zero. Memorising is easy: with thousands of weights and eight examples anyone should manage.

If it cannot, the problem is **in the code**. Not in the data, not in the size of the network, not in your patience. It is the check with the best ratio of cost to information there is.

### 4. Does everyone get a correction?

After `backward()` every weight has a gradient. Look at its average size, layer by layer. Two situations are suspicious.

**A layer with zero gradient.** It learns nothing. Maybe a `detach()` cut the connection, maybe that layer is never used.

**Gradients that fade towards the start.** Going back, the chain rule multiplies one number per layer. If those numbers are small, the product collapses. The slope of the sigmoid is at most 0.25, so after $n$ layers the signal is at most

$$
0.25^{\,n}
\qquad\text{for example}\qquad
0.25^{7} \approx 0.00006
$$

(times the effect of the weights). These are called **vanishing gradients**.

![Gradients layer by layer with sigmoid and ReLU](figures/grads.en.svg)

*With the sigmoid the first layer receives a signal a million times weaker than the last. With ReLU the line is much flatter.*

That is why modern networks use ReLU and its variants, a carefully designed **initialisation**, normalisation layers and **residual connections**, shortcuts that carry the signal back without weakening it.

### 5. Is the step the right size?

You judge the learning rate by looking at how much the weights change at each step, compared with how large they are:

$$
r = \frac{\lVert \Delta w \rVert}{\lVert w \rVert}
$$

$\lVert w \rVert$ is the length of the weight vector, $\Delta w$ the change just made. A common order of magnitude is **one thousandth**. Much less, and the network sleeps. Much more, and it risks breaking. It is a guide, not a law: small networks can take longer steps.

![The loss as the learning rate changes](figures/lr.en.svg)

*The good area is wide, but it ends with a cliff: just beyond it, training breaks.*

### 6. Only now, the curves

If all the rest passes, the code is healthy and it makes sense to reason about the curves.

![The four typical shapes](figures/shapes.en.svg)

*Learn to recognise them: each needs a different cure.*

| What you see | What it means | What you try |
|---|---|---|
| Two curves low and close | It is fine | Nothing, or some polishing |
| Training low, validation high | **Overfitting**: it memorised | More data, data augmentation, dropout, weight decay |
| Both high and close | **Underfitting**: the network is too simple | Larger network, more epochs, better features |
| Stuck at the initial value | It does not learn | Go back to point 1 |

Adding data to a network that is too simple is useless. Enlarging a network that memorises makes things worse. Diagnosis first, then the cure.

## Build it

### Step 1: looking

`load_digits` contains 1,797 handwritten digits, small ones: 8 pixels by 8. We print the first with characters, exactly as it reaches the network.

```python
import math, torch
from sklearn.datasets import load_digits
from torch import nn
torch.manual_seed(0)

digits = load_digits()                                     # 1,797 handwritten digits, 8 x 8 pixels
X = torch.tensor(digits.data, dtype=torch.float32) / 16    # from 0-16 to 0-1
y = torch.tensor(digits.target)
order = torch.randperm(len(X))
X, y = X[order], y[order]
Xtr, ytr, Xva, yva = X[:1200], y[:1200], X[1200:], y[1200:]

for row in Xtr[0].view(8, 8):                              # exactly what the network receives
    print("".join(" .:*#"[int(v * 4)] * 2 for v in row))
print("label:", ytr[0].item(), "  smallest and largest pixel:", X.min().item(), X.max().item())
print("examples per class:", torch.bincount(ytr).tolist())
```
```text
      ::**
    ::**::
    ##
    **
  ..**  ..::
    ******::**
    ::##....**
      ::****::
label: 6   smallest and largest pixel: 0.0 1.0
examples per class: [125, 121, 125, 124, 113, 124, 119, 117, 113, 119]
```

It is a 6, and the label says 6. The pixels go from 0 to 1. The classes have about the same number of examples. Ten seconds are enough, and three possible troubles are already ruled out.

Notice the line `X, y = X[order], y[order]`: inputs and labels are shuffled with **the same** order. Later we will see what happens otherwise.

### Step 2: the first loss

A healthy network and one with the weights of the last layer 50 times larger.

```python
loss_fn = nn.CrossEntropyLoss()

def network(scale=1.0):
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    with torch.no_grad():
        net[2].weight *= scale                             # scale 1 is what PyTorch does
    return net

print(f"ten classes at random: ln 10 = {math.log(10):.2f}")
for scale in (1, 50):
    print(f"scale {scale:2d}: first loss {loss_fn(network(scale)(Xtr), ytr).item():.2f}")
```
```text
ten classes at random: ln 10 = 2.30
scale  1: first loss 2.31
scale 50: first loss 8.77
```

The healthy network starts at 2.31, almost exactly $\ln 10$. The other at 8.77: before learning anything it will have to unlearn its certainties.

### Step 3: eight images by heart

`memorise` trains for 200 steps always on the same eight digits. We try the healthy network and one with a very common mistake: softmax applied inside the model, when the loss already applies it.

```python
def memorise(net, x, y, steps=200, lr=1e-2):
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_fn(net(x), y)
        loss.backward()
        optimizer.step()
    return loss.item()

print(f"8 images, healthy network: {memorise(network(), Xtr[:8], ytr[:8]):.4f}")

class WithSoftmax(nn.Module):                              # a classic slip: softmax twice
    def __init__(self):
        super().__init__()
        self.net = network()
    def forward(self, x): return self.net(x).softmax(1)

print(f"8 images, softmax twice:   {memorise(WithSoftmax(), Xtr[:8], ytr[:8]):.4f}")
```
```text
8 images, healthy network: 0.0002
8 images, softmax twice:   1.4612
```

The first gets to 0.0002. The second stops at 1.46 and cannot go lower. The reason is in the numbers: after the first softmax all the scores are between 0 and 1, so the second can never be really sure. The lowest possible loss is $\ln(1 + 9/e) \approx 1.46$.

In a normal training run you would have seen a loss going down and a decent accuracy. Here the flaw comes out in a second.

### Step 4: the gradients layer by layer

Eight layers one after the other, first with the sigmoid and then with ReLU. `:.0e` writes numbers in a compact form: `1e-08` means 0.00000001.

```python
def deep(activation):
    torch.manual_seed(0)
    layers = [nn.Linear(64, 32), activation()]
    for _ in range(6):
        layers += [nn.Linear(32, 32), activation()]
    return nn.Sequential(*layers, nn.Linear(32, 10))

def gradients(net):
    net.zero_grad()
    loss_fn(net(Xtr[:256]), ytr[:256]).backward()
    return [p.grad.abs().mean().item() for name, p in net.named_parameters() if "weight" in name]

for activation in (nn.Sigmoid, nn.ReLU):
    print(f"{activation.__name__:8s}", " ".join(f"{g:.0e}" for g in gradients(deep(activation))))
```
```text
Sigmoid  1e-08 9e-08 5e-07 4e-06 2e-05 2e-04 1e-03 2e-02
ReLU     1e-05 1e-05 1e-05 9e-06 1e-05 6e-05 9e-05 5e-04
```

Read the first row from right to left, the direction in which the correction travels: 0.02, then 0.001, and so on down to 0.00000001. The first layers, the ones that look at the pixels, will stay almost as they were born. With ReLU the difference between the first and the last is 50 times, not a million.

### Step 5: four learning rates

For each we take 100 steps and measure the ratio $r$ and the validation loss.

```python
def ratios(lr, steps=100):
    net = network()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    for step in range(steps):
        rows = torch.randint(0, 1200, (64,))
        optimizer.zero_grad()
        loss_fn(net(Xtr[rows]), ytr[rows]).backward()
        before = net[0].weight.detach().clone()
        optimizer.step()
    change = (net[0].weight - before).norm() / before.norm()
    return change.item(), loss_fn(net(Xva), yva).item()

print("learning rate   change per step   validation loss")
for lr in (0.0001, 0.01, 0.3, 30):
    change, loss = ratios(lr)
    print(f"{lr:13g}   {change:15.1e}   {loss:15.2f}")
```
```text
learning rate   change per step   validation loss
       0.0001           6.1e-06              2.30
         0.01           5.6e-04              2.24
          0.3           1.1e-02              0.32
           30           0.0e+00              8.34
```

- **0.0001**: each step changes the weights by 6 parts in a million. The loss is still 2.30, as at the start. It sleeps.
- **0.01**: it moves, but slowly.
- **0.3**: 1% per step, and the loss drops to 0.32. It is more than the famous thousandth, and in this small network it is perfectly fine.
- **30**: loss 8.34, and **zero** change. The network has not stopped because it learnt: it is dead. A huge step switched off all the ReLU neurons, which now answer zero to any image and no longer receive gradients.

### Step 6: five networks, four flaws

Let us put the checks together on five cases: a healthy network, huge initial weights, double softmax, one `detach()` too many and labels shuffled on their own. "Silent tensors" counts the weights that receive no correction.

```python
def fit(net, x, y, epochs=60, lr=3e-3, zero=True):
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    curve = []
    for _ in range(epochs):
        for rows in torch.randperm(len(x)).split(64):
            if zero: optimizer.zero_grad()
            loss = loss_fn(net(x[rows]), y[rows])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            curve.append((loss_fn(net(x), y).item(), loss_fn(net(Xva), yva).item()))
    return curve

class Cut(nn.Module):                                      # a detach() in the wrong place
    def __init__(self):
        super().__init__()
        self.net = network()
    def forward(self, x): return self.net[2](torch.relu(self.net[0](x)).detach())

def examine(name, make, answers):
    first = loss_fn(make()(Xtr), answers).item()
    small = memorise(make(), Xtr[:8], answers[:8])
    net = make()
    loss_fn(net(Xtr), answers).backward()
    silent = sum(p.grad is None or not p.grad.any() for p in net.parameters())
    trained = make()
    fit(trained, Xtr, answers, epochs=20)
    hits = (trained(Xva).argmax(1) == yva).float().mean()
    print(f"{name:15s} {first:5.2f}  {small:9.4f}  {silent:14d}  {hits:10.1%}")

print("                first  one batch  silent tensors  validation")
examine("healthy", network, ytr)
examine("bad start", lambda: network(50), ytr)
examine("softmax twice", WithSoftmax, ytr)
examine("detach", Cut, ytr)
examine("shuffled labels", network, ytr[torch.randperm(1200)])
```
```text
                first  one batch  silent tensors  validation
healthy          2.31     0.0002               0       96.8%
bad start        8.77     0.0000               0       96.6%
softmax twice    2.30     1.4612               0       95.6%
detach           2.31     0.0900               2       85.4%
shuffled labels  2.31     0.0008               0        5.9%
```

Read the table by columns: each check finds a **different** flaw.

- The first loss only exposes the huge weights.
- The eight images by heart expose the double softmax, stuck at 1.46.
- The gradients expose the `detach()`: two tensors receive nothing. Memorising gives only a faint clue, 0.09.
- The last column, the one everybody looks at, gives 96.6% and 95.6% to two faulty networks. You would think they are fine.

And the shuffled labels? They pass **all** the automatic checks: the network memorises absurdities too. On the validation set it scores 5.9%, worse than guessing. The only way to find out why is to go back to step 1 and look.

### Step 7: reading the curves

Three situations with healthy code: a network with only two inner neurons, a normal one with 60 images, a normal one with all of them.

```python
def small(width):
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(64, width), nn.ReLU(), nn.Linear(width, 10))

curves = {"tiny network": fit(small(2), Xtr, ytr, 80),
          "60 images": fit(small(64), Xtr[:60], ytr[:60], 200),
          "all the images": fit(small(64), Xtr, ytr, 80)}
for name, curve in curves.items():
    print(f"{name:15s} training {curve[-1][0]:.3f}  validation {curve[-1][1]:.3f}")
```
```text
tiny network    training 0.936  validation 0.966
60 images       training 0.008  validation 0.751
all the images  training 0.006  validation 0.094
```

![The curves of the three networks](figures/real.en.svg)

*On the left the network is too simple. In the middle it memorises. On the right it has everything it needs.*

The tiny network has two high, almost equal curves: giving it more images would change nothing. The one with 60 images has 0.008 on one side and 0.751 on the other: enlarging it would be pointless, it needs examples.

Run it: `python learn.py run 16`.

## In production

### The checks become a test

Steps 2, 3 and 4 take a few seconds and run on a CPU. Put them among the project's automatic tests: whoever changes the model finds the flaw before occupying a GPU for a night.

```python
def test_model_can_learn():
    model, (x, y) = build_model(), next(iter(train_loader))
    x, y = x[:8], y[:8]
    first = loss_fn(model(x), y)
    assert abs(first.item() - math.log(NUM_CLASSES)) < 0.7, "strange first loss"
    first.backward()
    silent = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()]
    assert not silent, f"no gradient for {silent}"
    assert memorise(model, x, y) < 0.05, "cannot memorise eight examples"
```

The test starts from a batch of the **real** DataLoader, so it also checks the data preparation.

### What to log during a long training run

| How often | What | What it tells you |
|---|---|---|
| Every 10-50 steps | Loss, learning rate, gradient norm | Whether it is about to break |
| Every epoch | Validation loss and metrics | Whether it is memorising |
| Every epoch | The same 16 predictions, with image or text | What it really gets wrong |
| Now and then | Time per step, GPU usage | Whether you are wasting money |

Concrete predictions are the most underrated. A falling loss can hide a model that always answers with the most frequent class: looking at sixteen examples you notice at once.

### If the loss becomes NaN

`NaN` means "not a number", and once it appears it spreads to everything. The most frequent causes: a learning rate that is too high, a division by zero, the logarithm of zero, a missing value in the data. Proceed like this:

1. check that the inputs do not already contain NaN: `torch.isfinite(x).all()`;
2. lower the learning rate ten times;
3. turn on `torch.autograd.set_detect_anomaly(True)`, which points at the guilty operation. It slows things down a lot, so turn it off afterwards.

### Start from something that works

Before inventing an architecture, reproduce a known example and check you get its numbers. Then change **one thing at a time**, keeping a record. It is slower for one day and faster for the whole rest of the project.

## Where it breaks

**You change three things at once.** If it improves you do not know why, and if it gets worse neither. One change, one training run, one line in the record.

**Different preprocessing between training and validation.** You normalise only the first, and validation collapses. It looks like overfitting, but it is two different formats. Print minimum, maximum and mean of a batch of each.

**You memorise with dropout on.** The check fails even if the network is healthy. Turn off dropout, weight decay and data augmentation before trying.

**You trust the final accuracy.** In step 6 two broken networks were above 95%. On a harder problem those flaws would cost you precious points, and you would never know.

**You raise the number of epochs and hope.** If after a few hundred steps the loss is still $\ln K$, patience will not be enough. Go back to step 1.

**You do not fix the seed while hunting a flaw.** If every run is different, you cannot know whether the change had an effect. Fix it during the search, then verify with others.

## Key terms

| Term | What it means |
|---|---|
| ln K | The loss of guessing at random among K classes |
| Overfitting one batch | Making it memorise a few examples, to check the code |
| Vanishing gradients | Corrections that fade towards the first layers |
| Initialisation | The values of the weights before starting |
| Residual connection | A shortcut that skips a layer and lets the signal through |
| Update ratio | How much the weights change at each step, relative to their size |
| Dead neuron | A ReLU neuron that always answers zero and no longer learns |
| Overfitting | Learning the examples instead of the rule |
| Underfitting | A network too simple for the problem |
| Data augmentation | Creating variants of the examples, such as rotating an image |
| NaN | "Not a number": the result of an impossible calculation |

## Exercise: Three instruments for a network that does not learn

- **`dead_units`** finds the switched-off neurons: those that after the ReLU give zero for **all** the examples of the batch. It returns the share for each ReLU layer. *Hint: a forward hook is a function PyTorch calls when a layer has finished. Remove them all at the end, with `try` / `finally`, otherwise they stay attached to the model.*
- **`update_ratios`** compares the size of the correction with that of the weight: `lr * |gradient| / |weight|`. Around 0.001 is fine, much more is unstable, much less does not learn. *Hint: consider only the parameters with at least two dimensions, that is the matrices, and skip those without a gradient.*
- **`disconnected`** lists the parameters that do not influence the loss, for example a layer created and never used. It must not change the gradients already computed. *Hint: `torch.autograd.grad(..., allow_unused=True)` returns the gradients without writing them into `.grad`; for disconnected parameters it gives `None`.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 16
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A network must choose among 50 classes. Which loss do you expect at the start? And if you found 0.3? *Hint: $\ln 50 \approx 3.91$; a loss that is too good at the start is suspicious.*
2. **Data not normalised.** In step 1 remove the division by 16 and multiply by 100. Which check notices? *Hint: start with the first loss.*
3. **Saving the sigmoid network.** Add `nn.LayerNorm(32)` after each hidden layer of `deep` and measure the gradients again. *Hint: just insert it in the `layers` list, before the activation.*
4. **A sixth flaw.** Invent one (for example a label off by one row: `answers.roll(1)`) and add a row to the table of step 6. Which column finds it? *Hint: maybe none.*

**Done when** you have taken a working network of yours, made three copies with a different flaw each, and someone else (or you, in a week) finds them in under fifteen minutes using only this list.

## Check your understanding

**1. A network for 10 classes starts with a loss of 8.77. What do you think?**

- **A.** It is normal, it still has to learn
- **B.** Something is wrong before even starting: guessing at random gives 2.30
- **C.** It needs more data

<details>
<summary>Answer</summary>

**B.** A loss higher than ln K means the network starts out already sure of wrong answers.

</details>

**2. The network cannot even memorise 8 examples. What do you do?**

- **A.** Look for a mistake in the code
- **B.** Collect more data
- **C.** Add dropout

<details>
<summary>Answer</summary>

**A.** Anyone can memorise eight examples. If it cannot, a piece is put together wrong: more data will not help.

</details>

**3. Training loss is 0.008, validation loss 0.75. What is the problem?**

- **A.** The network is too small
- **B.** The learning rate is too low
- **C.** Overfitting: you need more data, or a more restrained network

<details>
<summary>Answer</summary>

**C.** On the training set it is perfect, so it can learn. The flaw is that it learnt the examples and not the rule.

</details>

**4. Inputs and labels were shuffled each on their own. Which check reveals it?**

- **A.** The first loss
- **B.** Looking at a few examples with their label next to them
- **C.** The gradients of the layers

<details>
<summary>Answer</summary>

**B.** All the automatic checks pass: the network memorises even absurd labels. Only by looking at the data do you notice at once.

</details>

**5. In a deep network the first layers have gradients of 0.00000001 and the last ones 0.02. What is happening?**

- **A.** The first layers hardly learn: the signal fades on its way back
- **B.** The first layers have already learnt everything
- **C.** The batch is too large

<details>
<summary>Answer</summary>

**A.** These are vanishing gradients. ReLU, good initialisation, normalisation and residual connections avoid them.

</details>

## Go deeper

- [Andrej Karpathy: A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
- [Google: Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)
- [PyTorch: Debugging and visualisation with TensorBoard](https://docs.pytorch.org/tutorials/intermediate/tensorboard_tutorial.html)

---

[← 15. The training loop in PyTorch](../15-pytorch-training-loop/README.md) &nbsp;·&nbsp; [17. Convolutional networks: recognising a thing wherever it is →](../../03-classifying-images/17-convolutions/README.md)
