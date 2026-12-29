[Computer Vision Engineer from scratch](../../../README.md) / [Neural networks from scratch](../README.md)

# Optimisation: from gradient descent to Adam

You can compute the gradient. Now you learn to use it well: how long a step should be, why only a few examples are used at a time, and what Adam does, the most widely used way to train models.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/12-optimization/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/optimization)

## Why you need it

You are in the mountains, in fog, and you must get down to the valley. You can see only the ground under your feet. You feel which way it goes down, take a step, stop, feel again. Sooner or later you reach the bottom.

This is **gradient descent**, which you already used in the lesson on derivatives and in the previous one. The gradient says which way the ground rises, and you go the opposite way. But many decisions remain. How long should each step be? If it is too short you arrive tomorrow, if it is too long you jump over the valley and find yourself on the opposite slope, higher than before. If the valley is long and narrow, does it pay to bounce from side to side? And what if you end up in a hollow that is not the valley floor?

These are not details. **The same model, with the same data, can learn very well or learn nothing depending on how you take the steps.** When training goes wrong, the first suspect is almost always here.

This set of techniques is called **optimisation**, and the method that decides how to move the weights is called an **optimizer**. In this lesson you build them one after the other, each created to fix a flaw of the previous one:

- plain gradient descent, and the role of the **learning rate**;
- **momentum**, which does not get distracted by bouncing;
- **mini-batches**, which make training on millions of examples possible;
- **Adam**, the optimizer used to train almost all language models;
- the **learning rate schedule**, that is how to change the step length along the way.

At the end, in front of a line like `AdamW(lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)`, you will know what each number means.

## How it works

### Gradient descent, with numbers

The rule is a single line. At each step you subtract from the weight its gradient, multiplied by the learning rate $\eta$ ("eta"):

$$
w_{t+1} = w_t - \eta\,\nabla L(w_t)
$$

$w_t$ is the weight at step $t$, $L$ is the loss. Take the simplest valley there is, $L(w) = w^2$, with its bottom at $w = 0$. The derivative is $2w$. Start from $w = 4$ with $\eta = 0.1$:

- first step: $4 - 0.1 \cdot 8 = 3.2$
- second step: $3.2 - 0.1 \cdot 6.4 = 2.56$
- third step: $2.56 - 0.1 \cdot 5.12 = 2.048$

Each time the value is multiplied by 0.8. Note that the steps get shorter by themselves: near the bottom the ground is less steep, so the gradient is smaller. The learning rate is not the length of the step, but the number you multiply the slope by.

### How large should the learning rate be

Substitute the derivative into the rule, and for $w^2$ everything becomes clear:

$$
w_{t+1} = w_t - \eta \cdot 2 w_t = (1 - 2\eta)\,w_t
$$

At each step the weight is multiplied by $(1 - 2\eta)$. Everything depends on this number:

| $\eta$ | Factor | What happens |
|--:|--:|---|
| 0.01 | 0.98 | goes down, but very slowly: after 20 steps it is still at 2.67 |
| 0.4 | 0.2 | in 5 steps it has practically arrived |
| 0.95 | −0.9 | jumps from side to side, getting slowly closer |
| 1.05 | −1.1 | jumps from side to side **moving away**: after 20 steps it is at 27 |

![Three learning rates on the same valley](figures/learning-rate.en.svg)

*Too small: it never arrives. About right: a few steps. Too large: each step jumps over the bottom and lands higher.*

The boundary is exact. If the valley is $\frac{a}{2}w^2$, where $a$ is the **curvature** (how narrow and steep it is), gradient descent works only if:

$$
\eta < \frac{2}{a}
$$

A narrow valley calls for small steps. The trouble is that a real loss does not have a single curvature: it has a different one in every direction.

### The narrow valley problem

Imagine a long, narrow canyon. The walls are steep, the floor barely slopes. The gradient points almost entirely towards the opposite wall, and very little along the canyon. To avoid bouncing higher and higher you must take short steps, suited to the walls. But with such short steps you make no progress along the floor.

![Gradient descent, momentum and Adam in the same narrow valley](figures/valley.en.svg)

*The valley from above, 25 times steeper vertically than horizontally. Gradient descent zigzags, the other two much less.*

The ratio between the steepest direction and the gentlest one is called the **condition number**. In the figure it is 25. In neural networks it can be thousands. All the methods that follow are answers to this problem.

There is also a solution that comes before the optimizer: **putting the inputs on the same scale**. If one column holds ages between 0 and 100 and another incomes between 0 and 100,000, the valley is very narrow from the start. Standardising the data, as you did in the statistics lesson, makes it rounder.

### Momentum: a rolling ball

A person in the fog starts from standstill at every step. A rolling ball, instead, keeps its speed: if one push sends it left and the next one right, the two cancel out, while if they all point forward the ball accelerates.

**Momentum** does this. It keeps a velocity $v$ in memory, which at each step retains a part $\beta$ ("beta") of the previous one and adds the new gradient:

$$
v_t = \beta\,v_{t-1} + \nabla L(w_t) \qquad\qquad w_{t+1} = w_t - \eta\,v_t
$$

The typical value is $\beta = 0.9$: you keep 90% of the velocity. What happens if the gradient is always the same, $g$? The velocity grows, $g$, then $1.9g$, then $2.71g$, until it settles at:

$$
v = \frac{g}{1 - \beta} = 10\,g
$$

Ten times faster, in the direction where the push is constant. In the bouncing direction, instead, gradients change sign at every step and nearly cancel. Exactly what you need in a canyon.

### A few examples at a time: SGD

So far the gradient was exact. In real training the loss is an average over the whole dataset, and so is the gradient. With a million examples, each step would take a million forward and backward passes. Too many.

The statistics lesson offers the solution: to estimate an average you do not need the whole population, **a sample is enough**. At each step take a few random examples, say 32, and use the average of their gradients. This group is called a **mini-batch**, and the method **SGD**, *stochastic gradient descent* ("stochastic" means "with an element of chance").

The estimate is imprecise, but remember the formula for the standard error? The error shrinks with the square root of $n$. A batch 100 times larger gives a gradient only 10 times more precise, and costs 100 times as much. It pays to take many approximate steps rather than a few perfect ones.

![The loss against examples seen, for three batch sizes](figures/batches.en.svg)

*For the same number of examples seen. With one example at a time you learn quickly but with a lot of noise. With 2,000 at a time you only take four steps. With 32 you get the best of both.*

Three words you will meet all the time:

- the **batch size** is the number of examples per step;
- a **step** is one update of the weights;
- an **epoch** is a full pass over the whole dataset. With 2,000 examples and batches of 32, an epoch takes about 63 steps.

For modern models there is also a practical reason: a graphics card processes 32 examples in almost the same time as one. That is why people usually pick the largest batch that fits in memory.

### Adam: a tailor-made step for each weight

Momentum still uses the same learning rate for all the weights. But in a network some receive large gradients and others tiny ones. In a language model, for example, the weights tied to a rare word receive a gradient only when that word appears. With a single learning rate, either the former explode or the latter stand still.

**Adam** (from *adaptive moment estimation*) keeps two averages for each weight. The first is that of the gradients, as in momentum. The second is that of their **squares**, and measures how large they usually are, regardless of sign:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)\,g_t \qquad\qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\,g_t^2
$$

Then it divides the first by the square root of the second:

$$
w_{t+1} = w_t - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

Look at what that fraction produces. If a weight's gradients are always 0.001, the ratio is about 1. If they are always 1,000, it is still about 1. **What matters is no longer how large the gradient is, but how steady its direction is.** Each weight moves by at most about $\eta$ per step. That is why Adam works well with similar learning rates on very different models. $\epsilon$ ("epsilon") is a tiny number, $10^{-8}$, which only prevents division by zero.

The hats on $\hat m$ and $\hat v$ mark a correction. The two averages start from zero, so in the first steps they are too small. At the first step, with $\beta_1 = 0.9$, you would get $m_1 = 0.1\,g$, a tenth of the right value. To fix it you divide:

$$
\hat m_t = \frac{m_t}{1 - \beta_1^t} \qquad\qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}
$$

At the first step the denominator is 0.1 and everything falls into place. After a few dozen steps it is almost 1, and the correction disappears. Without it, the first step would be about three times too long: $\frac{0.1}{\sqrt{0.001}} \approx 3.2$.

### AdamW and weight decay

Very large weights are often the sign of a model that is learning by heart. **Weight decay** keeps them in check, shrinking them all by a small fraction $\lambda$ ("lambda") at each step:

$$
w_{t+1} = w_t - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} - \eta\,\lambda\,w_t
$$

If a weight is not useful, no gradient supports it and it slowly drifts towards zero. **AdamW** is Adam with this addition, applied directly to the weights and not mixed into the gradient. It is the standard choice for language models.

### Local minima, flat stretches and saddles

The fog hides another risk: stopping in a hollow that is not the lowest point.

![A loss with a local minimum, an almost flat stretch and the global minimum](figures/landscape.en.svg)

*Starting from the left, plain gradient descent stops in the first hollow.*

With a single weight it is a serious problem. With millions of weights, surprisingly, it is much less so. To be trapped in a local minimum the ground must rise in **every** direction, and with millions of directions that is rare. Far more common is the **saddle**, like the one on a horse: it goes up at the front and back, down at the sides. A way out exists, but near the centre the ground is almost flat, gradients are tiny and progress is slow. Momentum and the noise of mini-batches help to get through these areas.

### Changing pace along the way

At the beginning, far from the bottom, long steps pay off. Towards the end you need short ones, otherwise you keep circling the minimum without reaching it. The **learning rate schedule** decides how $\eta$ changes over time. The most common one has two phases:

![The learning rate climbs during warmup, then falls along a cosine](figures/schedule.en.svg)

*First the warmup, then a smooth descent to zero.*

- **Warmup**: the learning rate climbs from zero to its peak. At the start the weights are random, the gradients are unstable and Adam's averages rest on few values. Better to go slowly.
- **Cosine decay**: it falls along half a cosine wave. It stays high for a while, then drops, and stops gently:

$$
\eta_t = \eta_{\max} \cdot \frac{1 + \cos(\pi\,p)}{2}
$$

where $p$ goes from 0, right after the warmup, to 1, at the end. With $p = 0$ the cosine is 1 and the learning rate is at its peak. With $p = 1$ it is −1, and you reach zero.

### When a gradient explodes

Sometimes an unlucky batch produces a huge gradient, which in a single step ruins hours of training. The protection is called **gradient clipping**: if the norm of the gradient exceeds a limit, you shorten it to the limit, keeping its direction.

$$
g \leftarrow g \cdot \min\left(1,\ \frac{c}{\lVert g \rVert}\right)
$$

With $c = 1$, a gradient of length 500 is divided by 500. One of length 0.5 stays as it is.

## Build it

### Step 1: five learning rates on the same valley

We start from 4 and follow the rule on $x^2$.

```python
import numpy as np

def descend(lr, start=4.0, steps=20):
    x, path = start, [start]
    for _ in range(steps):
        x = x - lr * 2 * x                   # the derivative of x² is 2x
        path.append(x)
    return path

for lr in (0.01, 0.1, 0.4, 0.95, 1.05):
    path = descend(lr)
    print(f"learning rate {lr:<5} after 5 steps {path[5]:8.3f}   after 20 steps {path[20]:9.4f}")
```
```text
learning rate 0.01  after 5 steps    3.616   after 20 steps    2.6704
learning rate 0.1   after 5 steps    1.311   after 20 steps    0.0461
learning rate 0.4   after 5 steps    0.001   after 20 steps    0.0000
learning rate 0.95  after 5 steps   -2.362   after 20 steps    0.4863
learning rate 1.05  after 5 steps   -6.442   after 20 steps   26.9100
```

Between 0.95 and 1.05 the difference looks tiny, but the first arrives and the second explodes. It is the boundary $\eta < \frac{2}{a}$, which here is exactly 1.

### Step 2: the narrow valley

Now there are two weights, with curvatures 1 and 25. The limit comes from the steepest direction: $\frac{2}{25} = 0.08$.

```python
curvature = np.array([1.0, 25.0])            # gentle in one direction, steep in the other

def loss(p):
    return 0.5 * (curvature * p ** 2).sum()

def grad(p):
    return curvature * p

def gradient_descent(lr, steps=60):
    p = np.array([-4.0, 1.0]); path = [p]
    for _ in range(steps):
        p = p - lr * grad(p); path.append(p)
    return np.array(path)

for lr in (0.01, 0.075, 0.081):
    print(f"learning rate {lr}: loss after 60 steps {loss(gradient_descent(lr)[-1]):.4f}")
```
```text
learning rate 0.01: loss after 60 steps 2.3950
learning rate 0.075: loss after 60 steps 0.0007
learning rate 0.081: loss after 60 steps 241.9772
```

With 0.01 you are still far away, with 0.075 you arrive, with 0.081, just past the limit, the loss climbs to 242. In real training nobody tells you where the boundary is: you find it by trying.

### Step 3: momentum and Adam

The two functions follow the formulas line by line. `m` and `v` are vectors: each weight has its own average.

```python
def momentum(lr, beta=0.8, steps=60):
    p = np.array([-4.0, 1.0]); velocity = np.zeros(2); path = [p]
    for _ in range(steps):
        velocity = beta * velocity + grad(p)     # keep part of the previous direction
        p = p - lr * velocity; path.append(p)
    return np.array(path)

def adam(lr, beta1=0.9, beta2=0.999, eps=1e-8, steps=60):
    p = np.array([-4.0, 1.0]); m, v = np.zeros(2), np.zeros(2); path = [p]
    for t in range(1, steps + 1):
        g = grad(p)
        m = beta1 * m + (1 - beta1) * g          # average of the gradients
        v = beta2 * v + (1 - beta2) * g ** 2     # average of their squares
        m_hat, v_hat = m / (1 - beta1 ** t), v / (1 - beta2 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps); path.append(p)
    return np.array(path)

paths = {"gradient descent": gradient_descent(0.075), "momentum": momentum(0.04), "adam": adam(0.4)}
for name, path in paths.items():
    print(f"{name:17s} loss after 20 steps {loss(path[20]):.4f}   after 60 {loss(path[60]):.6f}")
```
```text
gradient descent  loss after 20 steps 0.4137   after 60 0.000693
momentum          loss after 20 steps 0.2354   after 60 0.000015
adam              loss after 20 steps 0.6029   after 60 0.009753
```

After 60 steps, momentum has a loss more than forty times lower than gradient descent. And Adam? Here it comes last, and it is only fair to say so. In such a simple valley, with a learning rate already chosen to perfection, simple methods win. Adam shines when there are millions of weights, gradients differ widely in size and nobody knows the curvatures in advance, which is almost always.

### Step 4: mini-batches

We predict the price of a house from its size, with simulated data. After standardising both columns a single weight is enough. We train the same model three times, always with 8,000 examples in total, but split in different ways.

```python
rng = np.random.default_rng(0)
size = rng.uniform(50, 150, 2000)                         # square metres
price = 40 + 2.5 * size + rng.normal(0, 20, 2000)         # thousands of euros
x = (size - size.mean()) / size.std()
y = (price - price.mean()) / price.std()

def train(batch_size, lr=0.1, examples=8000):
    w, seen, history = 0.0, 0, []
    while seen < examples:
        pick = rng.integers(0, len(x), batch_size)        # a few random examples
        g = 2 * ((w * x[pick] - y[pick]) * x[pick]).mean()
        w -= lr * g
        seen += batch_size
        history.append(((w * x - y) ** 2).mean())
    return history

for batch_size in (1, 32, 2000):
    h = train(batch_size)
    print(f"batch of {batch_size:4d}: {len(h):4d} steps, final loss {np.mean(h[-3:]):.4f}")
```
```text
batch of    1: 8000 steps, final loss 0.0728
batch of   32:  250 steps, final loss 0.0708
batch of 2000:    4 steps, final loss 0.3309
```

The number reported is the average of the last three steps. With batches of 2,000 the gradient is very precise, but you take only four steps and stop halfway. With batches of 32 you get almost to the lowest possible value, which here is about 0.071: the rest is noise in the prices, which no model can predict.

### Step 5: warmup and cosine

The function returns the learning rate for each step. Below 100 steps it climbs in a straight line, then it falls with the cosine formula.

```python
def schedule(step, total=1000, warmup=100, peak=3e-4):
    if step < warmup:
        return peak * step / warmup                       # climb in a straight line
    progress = (step - warmup) / (total - warmup)
    return peak * 0.5 * (1 + np.cos(np.pi * progress))    # then down along a cosine

for step in (0, 50, 100, 550, 1000):
    print(f"step {step:4d}: learning rate {schedule(step):.6f}")
```
```text
step    0: learning rate 0.000000
step   50: learning rate 0.000150
step  100: learning rate 0.000300
step  550: learning rate 0.000150
step 1000: learning rate 0.000000
```

### Step 6: gradient clipping

The first gradient has length 0.5 and passes untouched. The second has length 500 and is shortened to 1.

```python
def clip(g, max_norm=1.0):
    size = np.linalg.norm(g)
    return g * min(1.0, max_norm / size)

print("ordinary gradient ", clip(np.array([0.3, 0.4])))
print("exploding gradient", clip(np.array([300.0, 400.0])))
```
```text
ordinary gradient  [0.3 0.4]
exploding gradient [0.6 0.8]
```

The direction is the same, 3 to 4: only the length changes.

Run it: `python learn.py run 12`.

## In production

### The full loop in PyTorch

All the pieces of the lesson, one per line. The comment says which:

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=100)
cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=900)
scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[100])

for x, y in loader:                                              # mini-batch
    loss = loss_fn(model(x), y)                                  # forward
    optimizer.zero_grad()                                        # forget the old gradients
    loss.backward()                                              # backward
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)      # clipping
    optimizer.step()                                             # Adam
    scheduler.step()                                             # new learning rate
```

### How to choose the learning rate

It is the most important number in the whole training. A method that works: try 1e-5, 1e-4, 1e-3 and 1e-2 for a few hundred steps. Pick the largest that lowers the loss without jumps, and reduce it by 2 or 3 times to be safe. Some starting points with AdamW:

| Situation | Learning rate |
|---|--:|
| Small network from scratch | 1e-3 |
| Transformer from scratch | 1e-4 to 6e-4 |
| Fine-tuning an already trained model | 1e-5 to 5e-5 |

For fine-tuning it is much lower, because the weights are already good and must not be ruined.

### If you change the batch, check the learning rate again

A larger batch gives a more reliable gradient and allows longer steps. With SGD a simple rule is often used: double the batch, double the learning rate. With Adam the increase is usually more cautious, around the square root of the ratio.

### What to log

At every step save the loss, the learning rate and the **norm of the gradient** before clipping. If the latter grows slowly for hundreds of steps, training is about to break, and you notice before the loss shows it.

## Where it breaks

**The loss becomes `nan` or explodes.** Almost always the learning rate is too high. Divide it by 10. If it happens only now and then, add gradient clipping.

**The loss does not go down.** It may be too low, but check the rest first. Try training the model on just ten examples: if it cannot learn them by heart there is a bug in the code, and changing the optimizer will not fix it.

**The loss drops at once and then gets stuck high.** The learning rate was so large that it pushed the weights into a bad area. Try a lower value or a longer warmup.

**You do not shuffle the data.** If the dataset is sorted, all the cats first and then all the dogs, each batch holds a single class and the model swings from one answer to the other. Shuffle at every epoch.

**You compare learning rates across optimizers.** 0.1 is normal for SGD and disastrous for Adam. The learning rate must be chosen again for each optimizer.

**You resume training having saved only the weights.** Adam has two averages per weight. If you do not save them, they go back to zero when you restart and the loss jumps. Save `optimizer.state_dict()` and the state of the scheduler too.

## Key terms

| Term | What it means |
|---|---|
| Optimizer | The method that decides how to move the weights from the gradient |
| Learning rate | The number the gradient is multiplied by at each step |
| Curvature | How narrow and steep a valley is in a given direction |
| Momentum | Keeping part of the speed of the previous steps |
| Mini-batch | The small group of examples used for one step |
| SGD | Gradient descent with randomly chosen mini-batches |
| Step | One update of the weights |
| Epoch | A full pass over the whole dataset |
| Adam | An optimizer that adapts the step to each weight |
| Weight decay | Shrinking all the weights a little at each step |
| Local minimum | A point lower than its neighbours, but not the lowest of all |
| Saddle | A flat point from which you go up in some directions and down in others |
| Schedule | How the learning rate changes during training |
| Warmup | The initial phase, when the learning rate climbs from zero |
| Gradient clipping | Shortening gradients that are too long |

## Exercise: Your own optimizer, piece by piece

Write what sits behind the `AdamW(...)` line of every training program: a step of SGD with momentum, a step of AdamW, the learning rate with warmup and cosine decay, and gradient clipping.

The weights arrive as a list of arrays, because a network has one per layer, and must be changed in place with `p -= ...`. Watch two details that the tests check. Adam's correction counts steps starting from 1. And in clipping there is a single norm, computed over all the arrays together: if you shortened each array on its own, you would change the direction of the step.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 12
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Predict, then try.** For $L(w) = 5w^2$, what is the largest learning rate that does not make everything explode? Work it out, then check with a value just below and one just above. *Hint: write $5w^2$ in the form $\frac{a}{2}w^2$ and find $a$.*
2. **Find the best momentum.** In the valley of step 2 try `beta` equal to 0, 0.5, 0.8, 0.9 and 0.99 with `lr=0.04`. Which arrives first? Why does 0.99 do worse? *Hint: draw the path, do not look only at the final loss.*
3. **Adam without correction.** Remove `m_hat` and `v_hat` and use `m` and `v` directly. How long is the first step compared with before? *Hint: compare it with the 3.2 worked out in the lesson.*
4. **Escape from the hollow.** Write a function with a local and a global minimum, such as $x^4 - 4x^2 + x$. Starting from $x = 2$, gradient descent ends up in the wrong one. Can you get out with momentum? *Hint: try different combinations of `lr` and `beta`.*

**Done when**, faced with a loss curve that explodes, one that does not go down and one that swings, you can say for each what you would change first.

## Check your understanding

**1. The loss goes up at every step and after a while becomes nan. What is the first thing to try?**

- **A.** Increase the learning rate
- **B.** Reduce the learning rate, for example by 10 times
- **C.** Add more data

<details>
<summary>Answer</summary>

**B.** It is the typical sign of steps that are too long: you jump over the minimum every time and land higher than before.

</details>

**2. What does momentum do in a narrow valley?**

- **A.** It makes the valley steeper
- **B.** It always finds the global minimum
- **C.** It dampens the bouncing from side to side and speeds up along the bottom

<details>
<summary>Answer</summary>

**C.** Pushes that keep changing sign cancel out in the average, those that always point the same way add up.

</details>

**3. Why use mini-batches of a few dozen examples instead of the whole dataset at every step?**

- **A.** Because a rough estimate of the gradient costs far less, and allows many more steps
- **B.** Because the gradient is more precise
- **C.** Because that way the whole dataset is always used

<details>
<summary>Answer</summary>

**A.** The error of the estimate shrinks only with the square root of the number of examples. A hundred times more data gives a gradient only ten times more precise.

</details>

**4. What is special about Adam compared with gradient descent?**

- **A.** It does not need the gradient
- **B.** It adapts the length of the step to each single weight
- **C.** It does not need a learning rate

<details>
<summary>Answer</summary>

**B.** It divides by the typical size of that weight's gradients, so weights with tiny gradients and weights with huge ones move at a similar pace.

</details>

**5. Why does training start with a warmup?**

- **A.** To warm up the graphics card
- **B.** To see more data at the beginning
- **C.** Because early gradients are unstable, and long steps could ruin everything

<details>
<summary>Answer</summary>

**C.** The weights are still random and Adam's averages rest on few steps. You start slowly and speed up once the direction is reliable.

</details>

## Go deeper

- [Why Momentum Really Works (interactive)](https://distill.pub/2017/momentum/)
- [An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/)
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)

---

[← 11. Backpropagation and autograd from scratch](../11-gradients-autodiff/README.md) &nbsp;·&nbsp; [13. Your first complete neural network →](../13-neural-network/README.md)
