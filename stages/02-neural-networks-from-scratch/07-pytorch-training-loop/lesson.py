"""The PyTorch training loop, line by line

Dataset, loop, validation and checkpoints: the skeleton you will reuse in every project.
https://futureintelligence.space/academy/paths/computer-vision-engineer/pytorch-training-loop
"""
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
