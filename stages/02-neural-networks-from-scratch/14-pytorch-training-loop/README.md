[Computer Vision Engineer from scratch](../../../README.md) / [Neural networks from scratch](../README.md)

# The training loop in PyTorch

Five lines repeated thousands of times: that is how almost every neural network learns. You write them one by one, add validation and checkpoints, and learn to resume an interrupted training.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/14-pytorch-training-loop/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/pytorch-training-loop)

## Why you need it

You have already built a neural network with NumPy, writing every derivative by hand. It was useful, but try it with a hundred-layer network: you would never finish. **PyTorch** computes the derivatives for you and, if you have a graphics card, does the maths dozens of times faster.

What it does not do is organise the work. Showing the examples, measuring the error, correcting the weights, checking whether the network is really learning: this sequence is called the **training loop**, and you write it.

The good news is that it is always the same. The loop that recognises handwritten digits and the one that trains a language model have the same five lines. What changes is the data, the model and the amount of hardware.

In this lesson you will write a training loop to reuse in every project. You will learn:

- what tensors, `Dataset` and `DataLoader` are for;
- the five operations of each step, and why they are in that order;
- to check the validation set and keep the best model;
- the difference between `train` and `eval` mode;
- to resume an interrupted training run as if nothing had happened.

## How it works

### Tensors: arrays with a long memory

A **tensor** is the NumPy array you already know, with two extra abilities. It can live on the **GPU** (the graphics card, which does thousands of multiplications at once). And it can **remember** which operations it came from: if you write `requires_grad=True`, PyTorch notes every calculation in a graph, and when you call `backward()` it goes through it backwards with the chain rule. It is the autograd engine you built by hand, in an industrial version.

### Batches and epochs

With 1,600 examples you do not take one step for each, nor a single one for all. You use small groups, called **batches** (or mini-batches). A full pass over all the examples is called an **epoch**.

![An epoch split into 25 batches](figures/batches.en.svg)

*Each batch is a table: 64 rows, one per example, and 10 columns, one per number.*

If there are $n$ examples and batches of $B$, each epoch has

$$
\text{steps per epoch} = \left\lceil \frac{n}{B} \right\rceil
$$

The brackets with corners at the top mean "round up": the last batch can be smaller. With 1,600 and 64 you get 25 steps.

In PyTorch two objects take care of it:

- the **`Dataset`** can hand you example number *i*;
- the **`DataLoader`** fetches the examples, shuffles them at every epoch, groups them into batches.

Shuffling matters. If the first thousand rows all belong to class 0, the network learns to always answer 0, then it meets class 1 and forgets everything.

### The five operations

![The five operations of every step](figures/cycle.en.svg)

*The round repeats for every batch, thousands of times.*

1. **`optimizer.zero_grad()`** deletes the gradients of the previous batch. PyTorch adds them up instead of replacing them.
2. **`scores = model(x)`** computes the answers (forward).
3. **`loss = loss_fn(scores, y)`** measures the error with a single number.
4. **`loss.backward()`** computes the gradient of every weight. The weights do not change yet.
5. **`optimizer.step()`** moves the weights. In the simplest version, $w \leftarrow w - \eta \, \nabla_w L$; with AdamW the formula is the one you saw in the lesson on optimisation.

The order is not a whim. Resetting after `backward()` would throw away the work just done. Calling `step()` earlier would correct with the old gradients.

### Two phases, two behaviours

At the end of an epoch you check the network on the **validation set**, that is on examples it does not use to learn. In that phase you must change two things.

**The mode.** Some layers work differently while the network learns. The most famous is **dropout**, which at each step switches off a random part of the neurons. It keeps the network from relying on a few of them, a bit like a team that trains without two players each time. In the real match, though, all eleven play.

![Dropout during training and during use](figures/dropout.en.svg)

*`model.train()` switches it on, `model.eval()` switches it off.*

**The gradients.** If you do not have to correct the weights, noting the operations is a waste. `torch.inference_mode()` turns the recorder off: less memory, more speed.

### When to stop

![The two loss curves](figures/curves.en.svg)

*This is the training of the lesson. After epoch 11 the network only improves on what it has already seen.*

Training loss almost always goes down. Validation loss at some point stops and rises: it is **overfitting**, the network is memorising the noise too. Two countermeasures:

- you save a copy of the weights, a **checkpoint**, every time validation improves;
- you stop if it does not improve for a certain number of epochs. This is **early stopping**, and that number is called *patience*.

### Really resuming where you were

A two-day training run can be interrupted: the power goes out, the rented server is claimed by others. If you only saved the weights you can start again, but it is not the same. AdamW remembers, for each weight, an average of past gradients and one of their squares. And the random number generator decides which examples come next.

![A training run interrupted and resumed](figures/resume.en.svg)

*With the whole state saved, epochs 4, 5 and 6 are identical number by number.*

## Build it

### Step 1: having the derivatives computed

Two weights, two inputs, one desired answer: 4. By hand the chain rule gives $2 \cdot (\text{prediction} - 4) \cdot x$. Let us see if PyTorch agrees.

```python
import torch
from torch import nn
torch.manual_seed(0)

w = torch.tensor([2.0, -1.0], requires_grad=True)          # two weights to learn
x = torch.tensor([3.0, 1.0])
prediction = (w * x).sum()
loss = (prediction - 4) ** 2                               # we wanted 4
loss.backward()                                            # the chain rule, done for us
print("prediction", prediction.item(), " loss", loss.item())
print("gradient", w.grad.tolist(), " by hand", [2 * (5 - 4) * 3, 2 * (5 - 4) * 1])
```
```text
prediction 5.0  loss 1.0
gradient [6.0, 2.0]  by hand [6, 2]
```

Same result. `.item()` extracts the number from a tensor with a single value. The gradient ends up in `w.grad`, next to the weight it refers to.

### Step 2: the data, in small groups

We create 2,000 examples with a rule a linear network cannot learn: there is a **product** between the first two columns. A bit of noise makes the test realistic.

```python
from torch.utils.data import DataLoader, TensorDataset, random_split

X = torch.randn(2000, 10)                                  # 2,000 examples, 10 numbers each
rule = X[:, 0] * X[:, 1] + X[:, 2]                         # what the network must discover
y = (rule + 0.5 * torch.randn(2000) > 0).long()            # class 0 or 1, with a bit of chance
train, val = random_split(TensorDataset(X, y), [1600, 400])
train_dl = DataLoader(train, batch_size=64, shuffle=True)
val_dl = DataLoader(val, batch_size=400)

xb, yb = next(iter(train_dl))                              # the first batch
print("batches per epoch:", len(train_dl))
print("one batch:", tuple(xb.shape), xb.dtype, "  answers:", tuple(yb.shape), yb.dtype)
```
```text
batches per epoch: 25
one batch: (64, 10) torch.float32   answers: (64,) torch.int64
```

Always check these two lines. Inputs must be `float32`, the answers of a classification `int64`, that is the class number. Most first-day errors come from here.

### Step 3: the network

`nn.Sequential` puts the layers in a row. The loss is `CrossEntropyLoss`, which already contains the softmax: it wants the raw scores, not probabilities.

```python
def new_model():
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 2))

model = new_model()
for name, p in model.named_parameters():
    print(f"{name:9s} {str(tuple(p.shape)):9s} {p.numel():4d} numbers")
loss_fn = nn.CrossEntropyLoss()                            # wants the raw scores, not probabilities
print(f"first loss {loss_fn(model(xb), yb).item():.2f}, a coin gives {torch.tensor(2.).log():.2f}")
```
```text
0.weight  (64, 10)   640 numbers
0.bias    (64,)       64 numbers
3.weight  (2, 64)    128 numbers
3.bias    (2,)         2 numbers
first loss 0.76, a coin gives 0.69
```

834 numbers to find in all. The first loss is 0.76, close to the 0.69 of answering at random between two classes: it is the first sign that the pieces are put together properly. In the next lesson this check will become a habit.

### Step 4: the five lines

Three steps on the same batch, then a test: what happens if you forget the first line?

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
for step in range(3):
    optimizer.zero_grad()                                  # 1. forget the old gradients
    scores = model(xb)                                     # 2. answer
    loss = loss_fn(scores, yb)                             # 3. measure the mistake
    loss.backward()                                        # 4. find who is to blame
    optimizer.step()                                       # 5. correct the weights
    print(f"step {step}: loss {loss.item():.3f}")

size = lambda: model[0].weight.grad.norm().item()
for forget in (False, True):
    model.zero_grad()
    for _ in range(3):
        if not forget: model.zero_grad()
        loss_fn(model.eval()(xb), yb).backward()
    print("without zero_grad" if forget else "with zero_grad   ", f"gradient size {size():.3f}")
```
```text
step 0: loss 0.766
step 1: loss 0.732
step 2: loss 0.707
with zero_grad    gradient size 0.172
without zero_grad gradient size 0.516
```

The loss goes down at each step. Without `zero_grad()`, after three `backward()` calls the gradient is **exactly three times** as large. No error, no warning: just a training run that behaves strangely.

Sometimes this effect is used on purpose. If only 16 examples fit in memory but you want 64, you do four `backward()` calls and a single `step()`: it is called **gradient accumulation**.

### Step 5: the full loop

Now all together: 80 epochs, validation at each round, a checkpoint when it improves. `clip_grad_norm_` shortens gradients that are too long, as you saw in the lesson on optimisation.

```python
def evaluate(model):
    model.eval()                                           # dropout off
    with torch.inference_mode():                           # no bookkeeping for gradients
        loss = sum(loss_fn(model(x), t).item() * len(x) for x, t in val_dl) / len(val)
        right = sum((model(x).argmax(1) == t).sum().item() for x, t in val_dl)
    return loss, right / len(val)

def train_epoch(model, optimizer):
    model.train()                                          # dropout on
    total = 0.0
    for x, t in train_dl:
        optimizer.zero_grad()
        loss = loss_fn(model(x), t)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # no step can be too violent
        optimizer.step()
        total += loss.item() * len(x)                      # .item(): the number, not the graph
    return total / len(train)

model = new_model()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
best, history = 9.0, []
for epoch in range(80):
    learned, (loss, hits) = train_epoch(model, optimizer), evaluate(model)
    history.append((learned, loss, hits))
    if loss < best:
        best, best_epoch = loss, epoch
        torch.save(model.state_dict(), "best.pt")          # keep the best, not the last
    if epoch in (0, 5, 10, 20, 40, 79):
        print(f"epoch {epoch:2d}  training {learned:.3f}  "
              f"validation {loss:.3f}  accuracy {hits:.1%}")
model.load_state_dict(torch.load("best.pt", weights_only=True))
print(f"best epoch {best_epoch}: accuracy {evaluate(model)[1]:.1%}")
```
```text
epoch  0  training 0.607  validation 0.524  accuracy 77.5%
epoch  5  training 0.320  validation 0.313  accuracy 88.8%
epoch 10  training 0.266  validation 0.293  accuracy 88.5%
epoch 20  training 0.240  validation 0.285  accuracy 89.0%
epoch 40  training 0.224  validation 0.294  accuracy 87.5%
epoch 79  training 0.213  validation 0.327  accuracy 88.5%
best epoch 11: accuracy 89.0%
```

Read the two loss columns. The training one goes down to the end, from 0.607 to 0.213. The validation one reaches its minimum at epoch 11 and then rises to 0.327. Without checkpoints we would have kept the worse model.

Accuracy, instead, hardly moves, around 88-89%. The loss notices problems earlier, because it also sees a network that is wrong with growing confidence. That is why the checkpoint is decided on the loss.

One detail: `loss.item()` in the total. If you added up `loss`, PyTorch would keep the graph of every step in memory, until memory runs out.

### Step 6: train and eval

The same example, four times in a row.

```python
one = X[:1]
model.train()
print("dropout on: ", [round(model(one)[0, 0].item(), 2) for _ in range(4)])
model.eval()
print("dropout off:", [round(model(one)[0, 0].item(), 2) for _ in range(4)])
```
```text
dropout on:  [-1.16, -1.83, -1.61, -1.66]
dropout off: [-1.39, -1.39, -1.39, -1.39]
```

With dropout on the answer changes each time, off it is always the same. If you forget `model.eval()` in production, the same customer will get two different answers by refreshing the page.

### Step 7: the power goes out at epoch 3

We compare three six-epoch training runs: one without interruptions, one resumed with the whole state, one resumed with the weights only.

```python
def start():
    model = new_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    torch.manual_seed(7)
    return model, optimizer

model, optimizer = start()
for epoch in range(6):
    straight = train_epoch(model, optimizer)               # six epochs without stopping
    if epoch == 2:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "random": torch.get_rng_state()}, "checkpoint.pt")

for everything in (True, False):                           # the power went out after epoch 3
    model, optimizer = start()
    saved = torch.load("checkpoint.pt", weights_only=True)
    model.load_state_dict(saved["model"])
    if everything:
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["random"])
    for epoch in range(3):
        resumed = train_epoch(model, optimizer)
    print("everything saved:" if everything else "weights only:    ",
          f"loss {resumed:.6f}, without stopping {straight:.6f}")
```
```text
everything saved: loss 0.321915, without stopping 0.321915
weights only:     loss 0.322976, without stopping 0.321915
```

With the whole state the loss matches to the sixth decimal digit. With the weights only it differs. Here the difference is small, but in a long training run the loss makes a visible jump at each restart.

`weights_only=True` is a protection: a checkpoint file can contain hidden code, and this option accepts only data. Never open a file taken from the internet without it.

Run it: `python learn.py run 14`.

## In production

### The same loop on a GPU

The five lines stay the same. You add moving the data to the card and **mixed precision**: almost all the maths uses 16-bit numbers instead of 32, faster and lighter.

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.compile(new_model().to(device))              # compiled: slower first step, then faster
train_dl = DataLoader(train, batch_size=256, shuffle=True, num_workers=4,
                      pin_memory=True, persistent_workers=True)

for x, t in train_dl:
    x, t = x.to(device, non_blocking=True), t.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        loss = loss_fn(model(x), t)
    loss.backward()
    optimizer.step()
```

### Is it slow? Look at the data first

A GPU that waits costs as much as one that works. Open `nvidia-smi` during training: if usage stays low, almost always the batches do not arrive fast enough.

![The GPU waiting for data and the one always busy](figures/waiting.en.svg)

*With `num_workers` some processes prepare the next batches while the GPU computes.*

In order of gain, usually: `num_workers` and `pin_memory`, mixed precision, a larger batch, `torch.compile`. Measure after each change, one at a time.

### What to put in a checkpoint

| What | Why |
|---|---|
| Weights | They are the model |
| Optimizer state | Adam's averages |
| Scheduler state and step number | The right learning rate at the right moment |
| Random generators | The same order of the examples |
| Configuration and code version | In three months you will want to know how it was made |
| Best validation loss | Otherwise after resuming you overwrite a better model |

Write the file with a temporary name and rename it at the end. If the process dies halfway through writing, the previous checkpoint stays intact.

### Repeatable results

`torch.manual_seed(0)` makes training repeatable on the same machine. On a GPU some operations still vary slightly, and changing the PyTorch version can change the last digits. The realistic goal is not bit-for-bit identity, it is getting the same result **within the normal swing**. To know that swing, run the training with three different seeds.

### Do not rewrite it every time

Once the loop is clear, you can hand it to a library: Lightning, Accelerate or Hugging Face's `Trainer` take care of several GPUs, precision and checkpoints. It pays to use them after writing one by hand, because when something goes wrong you will need to know where to look.

## Where it breaks

**Validation runs in train mode.** Dropout stays on, the numbers look worse and change at each measurement. Put `eval()` inside the evaluation function, and `train()` at the start of each epoch.

**You apply softmax before the loss.** `CrossEntropyLoss` already does. Doing it twice raises no error: the network learns, but slowly and badly.

**You accumulate tensors instead of numbers.** `total += loss` keeps the whole history of the calculations. Memory grows at each step and training stops after an hour. Use `loss.item()`.

**You forget `shuffle=True`.** Data sorted by class teach one thing at a time, and each lesson erases the previous one.

**Model and data on different devices.** The error says "expected all tensors to be on the same device". Move both with `.to(device)`, and create the optimizer after moving the model.

**The average of the losses is wrong.** The last batch is often smaller. That is why in the lesson you multiply by `len(x)` and divide by the total number of examples.

## Key terms

| Term | What it means |
|---|---|
| Tensor | An array that can live on the GPU and remember which calculations made it |
| Training loop | The cycle that shows examples, measures the error and corrects the weights |
| Batch | The small group of examples used for one step |
| Epoch | A full pass over all the examples |
| DataLoader | The object that shuffles the examples and groups them into batches |
| Optimizer | The object that decides how far to move each weight |
| Dropout | Switching off some neurons at random during training |
| Checkpoint | A saved copy of the state of the training |
| Early stopping | Stopping when validation no longer improves |
| Gradient accumulation | Adding up the gradients of several batches before correcting |
| Mixed precision | Using 16-bit numbers where they are enough |

## Exercise: Stop, resume, get the same curve

The pieces of a training loop that must run for hours.

- **`learning_rate`** says which learning rate to use at each step: it rises in a straight line during the warmup, then falls along half a cosine down to `floor`. *Hint: after the warmup compute which fraction `t` of the way you are at, from 0 to 1, and use `(1 + cos(pi * t)) / 2`, which goes from 1 to 0.*
- **`EarlyStopping`** watches the validation loss and says two things: whether it is the best so far and whether it is time to stop. Only a fall larger than `min_delta` counts as an improvement. *Hint: any comparison with `NaN` is false, so write the condition so that a `NaN` ends up among the non-improvements.*
- **`save`** and **`load`** write and read back a checkpoint. It must contain model, optimizer, step number **and** the state of the random generator. If one is missing, training restarts but the curve is different. *Hint: `torch.get_rng_state()` and `torch.set_rng_state()`; to read use `weights_only=True`, which does not run code hidden in the file.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 14
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** You have 10,000 examples and batches of 128. How many steps does an epoch take? How many examples are in the last batch? *Hint: 78 full batches make 9,984 examples.*
2. **Gradient accumulation.** Change `train_epoch` so that it corrects the weights every 4 batches. *Hint: divide the loss by 4, and call `step()` and `zero_grad()` only when the counter is a multiple of 4.*
3. **Without dropout.** Remove `nn.Dropout` and try step 5 again. At which epoch does overfitting start? *Hint: compare `best_epoch` in the two cases, with three seeds.*
4. **Early stopping.** Stop the loop if validation does not improve for 10 epochs. How many epochs do you save? *Hint: a counter that goes back to zero at each improvement.*

**Done when** you have a script that accepts any dataset, you interrupt it halfway, start it again and get the same curve as a training run without interruptions.

## Check your understanding

**1. What happens if you forget optimizer.zero_grad()?**

- **A.** New gradients add up to the old ones and the steps become wrong
- **B.** PyTorch stops with an error
- **C.** Nothing, backward() already does it

<details>
<summary>Answer</summary>

**A.** PyTorch accumulates gradients without warning. In the lesson, after three times the gradient is three times larger.

</details>

**2. What is model.eval() for?**

- **A.** It computes the accuracy
- **B.** It switches to usage mode the layers that behave differently in training, such as dropout
- **C.** It deletes the gradients

<details>
<summary>Answer</summary>

**B.** Without eval() dropout keeps switching off random neurons, and the same image gets different answers.

</details>

**3. Training loss is still falling, validation loss has been rising for twenty epochs. Which model do you keep?**

- **A.** The last one, because it studied more
- **B.** The first one
- **C.** The one with the lowest validation loss

<details>
<summary>Answer</summary>

**C.** From that point on the network is memorising. That is why you save a checkpoint at each improvement.

</details>

**4. You want to resume a training run exactly where it stopped. What do you save?**

- **A.** Only the weights
- **B.** The weights, the state of the optimizer and that of the random generator
- **C.** The file with the code

<details>
<summary>Answer</summary>

**B.** Adam remembers averages of past gradients. If you lose them, it starts as if it were the first step.

</details>

**5. The GPU is 30% busy during training. What is the first suspect?**

- **A.** The GPU is broken
- **B.** The learning rate is too low
- **C.** Batches arrive too slowly from the CPU or the disk

<details>
<summary>Answer</summary>

**C.** The GPU is waiting. Usually it is enough to prepare batches in parallel with num_workers.

</details>

## Go deeper

- [PyTorch: Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)
- [PyTorch: Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- [PyTorch: Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

---

[← 13. Your first complete neural network](../13-neural-network/README.md) &nbsp;·&nbsp; [15. The network does not learn: how to find the problem →](../15-training-debugging/README.md)
