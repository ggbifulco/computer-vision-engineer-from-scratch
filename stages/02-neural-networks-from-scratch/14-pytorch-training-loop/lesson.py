"""The training loop in PyTorch

Five lines repeated thousands of times: that is how almost every neural network learns. You write them one by one, add validation and checkpoints, and learn to resume an interrupted training.
https://futureintelligence.space/academy/paths/computer-vision-engineer/pytorch-training-loop
"""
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

def new_model():
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 2))

model = new_model()
for name, p in model.named_parameters():
    print(f"{name:9s} {str(tuple(p.shape)):9s} {p.numel():4d} numbers")
loss_fn = nn.CrossEntropyLoss()                            # wants the raw scores, not probabilities
print(f"first loss {loss_fn(model(xb), yb).item():.2f}, a coin gives {torch.tensor(2.).log():.2f}")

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

one = X[:1]
model.train()
print("dropout on: ", [round(model(one)[0, 0].item(), 2) for _ in range(4)])
model.eval()
print("dropout off:", [round(model(one)[0, 0].item(), 2) for _ in range(4)])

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
