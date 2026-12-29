"""Optimisation: from gradient descent to Adam

You can compute the gradient. Now you learn to use it well: how long a step should be, why only a few examples are used at a time, and what Adam does, the most widely used way to train models.
https://futureintelligence.space/academy/paths/computer-vision-engineer/optimization
"""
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

def schedule(step, total=1000, warmup=100, peak=3e-4):
    if step < warmup:
        return peak * step / warmup                       # climb in a straight line
    progress = (step - warmup) / (total - warmup)
    return peak * 0.5 * (1 + np.cos(np.pi * progress))    # then down along a cosine

for step in (0, 50, 100, 550, 1000):
    print(f"step {step:4d}: learning rate {schedule(step):.6f}")

def clip(g, max_norm=1.0):
    size = np.linalg.norm(g)
    return g * min(1.0, max_norm / size)

print("ordinary gradient ", clip(np.array([0.3, 0.4])))
print("exploding gradient", clip(np.array([300.0, 400.0])))
