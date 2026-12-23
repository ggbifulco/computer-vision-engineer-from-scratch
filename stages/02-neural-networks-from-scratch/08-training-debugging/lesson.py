"""When the network will not learn

A diagnostic protocol: from a single batch to the curves, one suspect at a time.
https://futureintelligence.space/academy/paths/computer-vision-engineer/training-debugging
"""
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
