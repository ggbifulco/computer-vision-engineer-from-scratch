[Computer Vision Engineer from scratch](../../../README.md) / [Neural networks from scratch](../README.md)

# The PyTorch training loop, line by line

Dataset, loop, validation and checkpoints: the skeleton you will reuse in every project.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 80 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/07-pytorch-training-loop/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/pytorch-training-loop)

## Why you need it

You have already written backprop by hand, so PyTorch no longer has to teach you what happens, only to do it fast. The training loop is the same in every project, from a toy classifier to fine-tuning an LLM. It is worth owning one you trust.

## How it works

Each step has five moves, always in this order: **reset** gradients, **compute** predictions, **measure** the loss, **propagate** backwards, **update** the weights. Around the step sit three habits that separate an experiment from a guess:

- a fixed seed, so you can repeat the result;
- validation every epoch, in `eval` mode and without gradients;
- a checkpoint saved only when validation improves.

## Build it

A complete skeleton on synthetic data. Swap the dataset and the model, the rest stays.

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

X = torch.randn(2000, 10)
y = ((X[:, 0] * X[:, 1] + X[:, 2]) > 0).long()          # non-linear rule
train, val = random_split(TensorDataset(X, y), [1600, 400])
train_dl = DataLoader(train, batch_size=64, shuffle=True)
val_dl = DataLoader(val, batch_size=256)

model = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 2)).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
loss_fn = nn.CrossEntropyLoss()

@torch.inference_mode()
def evaluate():
    model.eval()
    hits = sum((model(x.to(device)).argmax(1) == t.to(device)).sum().item() for x, t in val_dl)
    return hits / len(val)

print("initial loss", loss_fn(model(X[:256].to(device)), y[:256].to(device)).item(), "expected ~0.69")
best = 0.0
for epoch in range(20):
    model.train()
    for x, t in train_dl:
        x, t = x.to(device), t.to(device)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), t)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # cheap insurance against spikes
        opt.step()
    acc = evaluate()
    if acc > best:
        best = acc
        torch.save({"model": model.state_dict(), "epoch": epoch, "acc": acc}, "best.pt")
print(f"best validation accuracy {best:.3f}")

state = torch.load("best.pt", weights_only=True)            # never unpickle untrusted files
model.load_state_dict(state["model"])
assert abs(evaluate() - best) < 1e-9
```

Run it: `python learn.py run 7`. On a laptop CPU it prints (times will differ):

```text
initial loss 0.691490888595581 expected ~0.69
best validation accuracy 0.958
```

## In production

When training is slow, check in order: is the GPU waiting for data? (`num_workers`, `pin_memory`); are you using mixed precision? (`torch.autocast`); have you tried `torch.compile`? Save the optimiser state in the checkpoint too, or resuming after an interruption will not truly resume.

## Where it breaks

- **Validating in train mode.** Dropout stays on and the numbers look worse and jumpy.
- **`losses.append(loss)`** keeps the whole graph at every step until memory runs out. Use `loss.item()`.
- **Forgotten shuffle.** If data is sorted by class, each batch teaches one thing and erases the previous one.

## Exercise: Stop, resume, same curve

Long runs get interrupted. Write the schedule, the early stopping and a checkpoint that restores **everything**: model, optimiser, step and random state. Forget one and the curve after resuming is a different experiment.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 7
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Turn the skeleton into a script with early stopping, a learning rate that warms up and then decays, and resume from checkpoint. **Done when** you interrupt training halfway, restart, and get the same curve as an uninterrupted run.

## Check your understanding

**1. What does `model.eval()` do?**

- **A.** Turns off gradient computation
- **B.** Changes how dropout and batch norm behave
- **C.** Freezes the weights

<details>
<summary>Answer</summary>

**B.** Gradients need `torch.no_grad()` or `inference_mode()`: these are separate switches.

</details>

**2. Which checkpoint should you keep?**

- **A.** The one with the best validation score
- **B.** The last one
- **C.** The one with the lowest training loss

<details>
<summary>Answer</summary>

**A.** The last one, and the lowest training loss, may already be overfitting.

</details>

## Go deeper

- [PyTorch: Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)
- [PyTorch: Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)

---

[← 6. A complete neural network in NumPy](../06-neural-network/README.md) &nbsp;·&nbsp; [8. When the network will not learn →](../08-training-debugging/README.md)
