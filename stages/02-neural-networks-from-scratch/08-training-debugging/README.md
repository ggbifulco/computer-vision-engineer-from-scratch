[Computer Vision Engineer from scratch](../../../README.md) / [Neural networks from scratch](../README.md)

# When the network will not learn

A diagnostic protocol: from a single batch to the curves, one suspect at a time.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/08-training-debugging/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/training-debugging)

## Why you need it

Neural networks fail silently. An ordinary bug raises an exception; a training bug yields a slightly worse model that you will explain away with "we need more data". The difference between losing an hour and losing a week is having an order in which to look.

## How it works

Go from the cheapest check to the most expensive and stop at the first failure.

1. **Look at the data** as the model sees it: after preprocessing, with labels beside it.
2. **Initial loss**: about `ln K` for *K* classes.
3. **Overfit one batch**: eight examples, no regularisation. The loss must drop almost to zero.
4. **Gradients per layer**: none at zero, none enormous.
5. **Update-to-weight ratio**: about one thousandth per step. Much higher is unstable, much lower is standing still.
6. **Full curves**: only now does it make sense to discuss data, capacity and regularisation.

## Build it

An automated pre-flight check. We run it on a healthy model and on one with a realistic bug: a stray `detach()`.

```python
import math, copy, torch
from torch import nn
torch.manual_seed(0)

def preflight(model, x, y, classes, steps=300, lr=1e-2):
    model, loss_fn = copy.deepcopy(model), nn.CrossEntropyLoss()
    report = {}
    first = loss_fn(model(x), y)
    report["initial loss near ln K"] = abs(first.item() - math.log(classes)) < 0.7
    first.backward()
    dead = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().max() == 0]
    report["every layer gets gradient"] = not dead
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    report["can memorise one batch"] = loss.item() < 0.05
    for check, ok in report.items(): print("  ", "PASS" if ok else "FAIL", check)
    if dead: print("   no gradient:", dead)

class Net(nn.Module):
    def __init__(self, bug=False):
        super().__init__()
        self.a, self.b, self.bug = nn.Linear(20, 32), nn.Linear(32, 4), bug
    def forward(self, x):
        h = torch.relu(self.a(x))
        return self.b(h.detach() if self.bug else h)   # the bug cuts the graph

x, y = torch.randn(8, 20), torch.randint(0, 4, (8,))
print("healthy"); preflight(Net(), x, y, 4)
print("buggy");   preflight(Net(bug=True), x, y, 4)
```

Look at the buggy case: the model **still memorises** the batch, because the last layer alone is enough. Only the gradient check exposes it. That is why one test is not sufficient.

Run it: `python learn.py run 8`. On a laptop CPU it prints (times will differ):

```text
healthy
   PASS initial loss near ln K
   PASS every layer gets gradient
   PASS can memorise one batch
buggy
   PASS initial loss near ln K
   FAIL every layer gets gradient
   PASS can memorise one batch
   no gradient: ['a.weight', 'a.bias']
```

## In production

Put the pre-flight in CI and run it on CPU at every model change: it takes seconds. During training always log the loss, learning rate, gradient norm and a few concrete predictions. Predictions tell you what curves hide, such as a model that always answers the most frequent class.

## Where it breaks

- **Changing three things at once.** If it improves you do not know why, and if it gets worse you do not either.
- **Labels and data shuffled separately.** The loss sits at `ln K` and everything else looks perfect.
- **Different preprocessing in training and validation**, such as a normalisation applied to only one of them.

## Exercise: A check-up for sick networks

When a loss does not fall, guessing is slow. Write three instruments that tell you where the problem is: units that are always off, layers whose updates are too large or too small, and parameters that receive no gradient at all.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 8
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Take a working network and plant three different bugs in three copies. Have a colleague, or yourself a week from now, diagnose them using only the protocol. **Done when** each bug is found in under fifteen minutes and you have added the missing check to the pre-flight.

## Check your understanding

**1. The model cannot memorise even 8 examples. What do you conclude?**

- **A.** You need more data
- **B.** You need more regularisation
- **C.** There is a bug in the pipeline or the model

<details>
<summary>Answer</summary>

**C.** Any healthy network can memorise a handful of examples. If it fails, data is not the issue.

</details>

**2. Training loss low, validation loss climbing back up. That is…**

- **A.** underfitting
- **B.** overfitting
- **C.** a learning rate that is too low

<details>
<summary>Answer</summary>

**B.** The model keeps improving on what it has seen and gets worse on everything else.

</details>

## Go deeper

- [Andrej Karpathy: A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
- [Google: Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)

---

[← 7. The PyTorch training loop, line by line](../07-pytorch-training-loop/README.md) &nbsp;·&nbsp; [9. Convolutions and receptive field →](../../03-recognising/09-convolutions/README.md)
