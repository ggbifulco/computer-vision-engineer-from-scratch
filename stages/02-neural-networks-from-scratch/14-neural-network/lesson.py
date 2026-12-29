"""Your first complete neural network

Put the whole module together: matrices, softmax, cross-entropy, backpropagation and mini-batches. With NumPy alone you build a network that separates three intertwined spirals.
https://futureintelligence.space/academy/paths/computer-vision-engineer/neural-network
"""
import numpy as np

def relu(z):
    return np.maximum(0, z)

x = np.array([[1.0, 2.0]])                                # one example, two numbers
W1 = np.array([[1.0, -1.0, 0.5], [0.5, 1.0, -1.0]])       # 2 inputs -> 3 neurons
b1 = np.array([0.0, -0.5, 1.0])
W2 = np.array([[1.0, -1.0], [0.5, 1.0], [-1.0, 2.0]])     # 3 neurons -> 2 classes

z1 = x @ W1 + b1
h1 = relu(z1)
logits = h1 @ W2
probs = np.exp(logits) / np.exp(logits).sum()
print("weighted sums", z1)
print("after ReLU   ", h1)
print("logits       ", logits)
print("probabilities", probs.round(3))

def spirals(per_class=200, classes=3, noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    points, labels = [], []
    for c in range(classes):
        radius = np.linspace(0.05, 1, per_class)
        angle = radius * 4 + c * 2 * np.pi / classes + rng.normal(0, noise, per_class)
        points.append(np.column_stack([radius * np.sin(angle), radius * np.cos(angle)]))
        labels.append(np.full(per_class, c))
    return np.concatenate(points), np.concatenate(labels)

X_train, y_train = spirals(seed=0)
X_test, y_test = spirals(seed=1)
print("training:", X_train.shape, " test:", X_test.shape, " classes:", np.unique(y_train))

class MLP:
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        pairs = list(zip(sizes, sizes[1:]))               # e.g. (2, 64), (64, 64), (64, 3)
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in pairs]
        self.b = [np.zeros(b) for a, b in pairs]

    def forward(self, X):
        self.h = [X]                                      # keep every layer: backward needs them
        for W, b in zip(self.W[:-1], self.b[:-1]):
            self.h.append(relu(self.h[-1] @ W + b))
        return self.h[-1] @ self.W[-1] + self.b[-1]       # no ReLU on the last layer

    def parameters(self):
        return self.W + self.b

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy(logits, y):
    return -np.log(softmax(logits)[np.arange(len(y)), y]).mean()

net = MLP([2, 64, 64, 3])
print("weights to train:", sum(p.size for p in net.parameters()))
start_loss = cross_entropy(net.forward(X_train), y_train)
print(f"loss before training {start_loss:.3f}   ln(3) = {np.log(3):.3f}")

def backward(net, logits, y):
    n = len(y)
    delta = softmax(logits)
    delta[np.arange(n), y] -= 1                           # probabilities minus right answer
    delta /= n
    dW, db = [], []
    for layer in reversed(range(len(net.W))):
        dW.insert(0, net.h[layer].T @ delta)
        db.insert(0, delta.sum(axis=0))
        delta = (delta @ net.W[layer].T) * (net.h[layer] > 0)   # weights, then ReLU
    return dW + db

small = MLP([2, 5, 4, 3])
X, y = X_train[::60], y_train[::60]
grads = backward(small, small.forward(X), y)
worst = 0
for p, g in zip(small.parameters(), grads):
    for i in np.ndindex(p.shape):
        old = p[i]
        p[i] = old + 1e-5; up = cross_entropy(small.forward(X), y)
        p[i] = old - 1e-5; down = cross_entropy(small.forward(X), y)
        p[i] = old
        worst = max(worst, abs((up - down) / 2e-5 - g[i]))
print("largest difference from the measured gradient:", f"{worst:.1e}")

def accuracy(net, X, y):
    return (net.forward(X).argmax(axis=1) == y).mean()

def train(net, X, y, X_new, y_new, epochs=200, batch_size=32, lr=0.1):
    rng, history = np.random.default_rng(0), []
    for epoch in range(epochs):
        order = rng.permutation(len(X))                   # a new random order every time
        for start in range(0, len(X), batch_size):
            pick = order[start:start + batch_size]
            grads = backward(net, net.forward(X[pick]), y[pick])
            for p, g in zip(net.parameters(), grads):
                p -= lr * g
        history.append((cross_entropy(net.forward(X), y),
                        cross_entropy(net.forward(X_new), y_new)))
    return history

linear, net = MLP([2, 3]), MLP([2, 64, 64, 3])
train(linear, X_train, y_train, X_test, y_test)
history = train(net, X_train, y_train, X_test, y_test)
for name, m in {"linear": linear, "network": net}.items():
    a, b = accuracy(m, X_train, y_train), accuracy(m, X_test, y_test)
    print(f"{name:8s} training {a:.1%}   test {b:.1%}")

X_few, y_few = spirals(per_class=30, noise=0.7, seed=0)    # few and noisy points
X_new, y_new = spirals(per_class=300, noise=0.7, seed=1)

big = MLP([2, 64, 64, 3])
overfit = train(big, X_few, y_few, X_new, y_new, epochs=600)
for epoch in (10, 50, 200, 600):
    seen, new = overfit[epoch - 1]
    print(f"epoch {epoch:3d}   training loss {seen:.3f}   test loss {new:.3f}")

best = min(range(600), key=lambda e: overfit[e][1])
print(f"lowest test loss {overfit[best][1]:.3f}, at epoch {best + 1}")
print(f"at the end: training {accuracy(big, X_few, y_few):.1%}, test {accuracy(big, X_new, y_new):.1%}")
