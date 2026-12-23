"""A complete neural network in NumPy

Forward pass, backprop and training on non-linear data, without a framework.
https://futureintelligence.space/academy/paths/computer-vision-engineer/neural-network
"""
import numpy as np
rng = np.random.default_rng(0)

def spirals(n=200, k=3):
    X, y = [], []
    for c in range(k):
        r = np.linspace(0.05, 1, n)
        t = 4 * r + c * 2 * np.pi / k + rng.normal(0, 0.15, n)
        X.append(np.c_[r * np.sin(t), r * np.cos(t)]); y += [c] * n
    return np.concatenate(X), np.array(y)

class MLP:
    def __init__(self, sizes):
        # He init keeps the variance stable through ReLU layers
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, x):
        self.inputs = []                        # what each layer saw, needed by backward
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            self.inputs.append(x)
            x = x @ W + b
            if i < len(self.W) - 1: x = np.maximum(0, x)
        return x                                # logits (batch, classes)

    def step(self, x, y, lr):
        z = self.forward(x)
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        loss = -np.log(p[np.arange(len(y)), y]).mean()
        g = p; g[np.arange(len(y)), y] -= 1; g /= len(y)
        for i in reversed(range(len(self.W))):
            x_in = self.inputs[i]
            g_prev = (g @ self.W[i].T) * (x_in > 0) if i > 0 else None
            self.W[i] -= lr * x_in.T @ g
            self.b[i] -= lr * g.sum(0)
            g = g_prev
        return loss

X, y = spirals()
order = rng.permutation(len(X)); X, y = X[order], y[order]
Xtr, ytr, Xte, yte = X[:480], y[:480], X[480:], y[480:]

for name, sizes in {"linear": [2, 3], "2 hidden layers": [2, 64, 64, 3]}.items():
    net = MLP(sizes)
    for epoch in range(400):
        for i in range(0, len(Xtr), 64):
            loss = net.step(Xtr[i:i+64], ytr[i:i+64], lr=0.2)
    acc = (net.forward(Xte).argmax(1) == yte).mean()
    print(f"{name:16s} test accuracy {acc:.2f}")
