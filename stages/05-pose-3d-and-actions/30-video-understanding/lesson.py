"""Understanding video: recognising actions over time

From a single photo you cannot tell whether a person is sitting down or standing up. You build networks that look at 16 frames together, discover when order matters and find actions inside a long video.
https://futureintelligence.space/academy/paths/computer-vision-engineer/video-understanding
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

ACTIONS = ["sits down", "stands up", "stays down", "stays up", "waves"]
T, SIZE = 16, 24                                                 # 16 frames of 24 x 24 pixels

def clips(n):
    """Small videos of a person seen from far away: a head, a body and a hand"""
    kind = torch.randint(0, 5, (n,))
    t = torch.linspace(0, 1, T)[None]
    start, long = torch.empty(n, 1).uniform_(0.1, 0.4), torch.empty(n, 1).uniform_(0.3, 0.5)
    down = ((t - start) / long).clamp(0, 1)                      # 0 = standing, 1 = sitting
    down = torch.stack([down, 1 - down, down * 0 + 1, down * 0, down * 0])[kind, torch.arange(n)]
    x = torch.empty(n, 1).uniform_(8, 16) + 0.3 * torch.randn(n, T)
    top = 3 + torch.empty(n, 1).uniform_(0, 3) + 8 * down
    swing = torch.where(kind[:, None] == 4, 1.0, 0.0) * torch.sin(t * 25 + 6 * torch.rand(n, 1))
    r = torch.arange(SIZE).float()
    dot = lambda cx, cy, s: torch.exp(-((r - cx[..., None, None]) ** 2
                                        + (r[:, None] - cy[..., None, None]) ** 2) / s)
    video = dot(x, top, 4) + dot(x, top + 6, 10) + dot(x + 4 + 2.5 * swing, top + 2, 2)
    return (video + 0.25 * torch.randn(n, T, SIZE, SIZE))[:, None], kind

X, y = clips(1200)
Xt, yt = clips(500)
print("videos:", tuple(X.shape), "= videos, channels, frames, rows, columns")
print("one second at 1080p, 25 frames:", f"{1920 * 1080 * 3 * 25 / 1e6:.0f} million numbers")

def block(i, o, time):
    """time=1 looks at each frame on its own, time=3 also at the frame before and the one after"""
    return nn.Sequential(nn.Conv3d(i, o, (time, 3, 3), (1, 2, 2), (time // 2, 1, 1), bias=False),
                         nn.BatchNorm3d(o), nn.ReLU())

class Net(nn.Module):
    def __init__(self, time):
        super().__init__()
        self.see = nn.Sequential(block(1, 12, time), block(12, 24, time), block(24, 48, time))
        self.last = nn.Linear(48, len(ACTIONS))
    def forward(self, x):
        return self.last(self.see(x).mean((2, 3, 4)))            # average over time too

def train(net, x, epochs=8):
    opt = torch.optim.AdamW(net.parameters(), lr=4e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(32):
            loss = F.cross_entropy(net(x[i]), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def answers(net, x): return net(x).argmax(1)

middle = lambda x: x[:, :, T // 2:T // 2 + 1]                    # only the central frame
photo, bag, video = train(Net(1), middle(X)), train(Net(1), X), train(Net(3), X)
right = lambda a, k=None: (a == yt)[slice(None) if k is None else yt == k].float().mean()
for name, a in (("one frame", answers(photo, middle(Xt))),
                ("16 frames, no order", answers(bag, Xt)),
                ("16 frames, with 3D", answers(video, Xt))):
    print(f"{name:<20}{right(a):.0%} | sits down {right(a, 0):.0%},",
          f"stands up {right(a, 1):.0%}")

back = Xt.flip(2)                                                # the same videos, played backwards
for name, net in (("no order", bag), ("with 3D", video)):
    a, b = answers(net, Xt), answers(net, back)
    swapped = (b[(yt == 0) & (a == 0)] == 1).float().mean()
    print(f"{name:<9} same answer backwards {(a == b).float().mean():.0%}",
          f"| 'sits down' becomes 'stands up' {swapped:.0%}")

count = lambda net: sum(p.numel() for p in net.parameters())
print("weights with 3 x 3 filters:", count(Net(1)), "| with 3 x 3 x 3:", count(Net(3)))

class Shift(nn.Module):
    """No extra weights: a few channels are borrowed from the previous and the next frame"""
    def forward(self, x):
        k, out = x.shape[1] // 4, x.clone()
        out[:, :k, 1:], out[:, :k, 0] = x[:, :k, :-1], 0         # from the past
        out[:, k:2 * k, :-1], out[:, k:2 * k, -1] = x[:, k:2 * k, 1:], 0     # from the future
        return out

shifted = Net(1)
shifted.see = nn.Sequential(block(1, 12, 1), Shift(), block(12, 24, 1), Shift(), block(24, 48, 1))
a = answers(train(shifted, X), Xt)
print(f"with the shift: {count(shifted)} weights, {right(a):.0%} right")

def flow(a, b):
    """Lucas-Kanade: one movement (right, down) that best explains how a becomes b"""
    gy, gx = np.gradient((a + b) / 2)
    A = np.c_[gx.ravel(), gy.ravel()]
    return np.linalg.lstsq(A, (a - b).ravel(), rcond=None)[0]

r = np.arange(SIZE)
blob = lambda x, y: np.exp(-((r - x) ** 2 + (r[:, None] - y) ** 2) / 5)
print("moved by (0.5, -0.3), found", flow(blob(12, 12), blob(12.5, 11.7)).round(2))
print("moved by (6, 0),      found", flow(blob(9, 12), blob(15, 12)).round(2))
vertical = np.array([[flow(v[i], v[i + 1])[1] for i in range(T - 1)] for v in Xt[:, 0].numpy()])
for k in (0, 1, 3):
    print(f"{ACTIONS[k]:<10} average vertical movement {vertical[yt == k].mean():+.2f}")

fps, seconds, fall = 25, 60, 0.8                                 # a fall lasts 0.8 seconds
rng = np.random.default_rng(0)
when = rng.uniform(0, seconds - fall, 10000)
for frames, window in ((16, 60), (16, 10), (16, 2)):
    step = window / frames                                       # seconds between two frames
    inside = np.floor((when + fall) / step) - np.floor(when / step)
    print(f"{frames} frames over {window:>2} s: one every {step:.2f} s,",
          f"in a fall there are {inside.mean():.1f}, none in {(inside == 0).mean():.0%} of cases")

torch.manual_seed(5)
def long_video():
    """Clips glued together: 3 quiet, one action, 3 quiet..."""
    parts, truth, at = [], [], 0
    for wanted in (3, 3, 0, 2, 2, 1, 3, 3, 4, 4, 3, 0, 2):
        x, k = clips(60); i = (k == wanted).nonzero()[0, 0]
        parts.append(x[i]); truth.append((at, at + T, wanted)); at += T
    return torch.cat(parts, 1), truth

movie, truth = long_video()
starts = range(0, movie.shape[1] - T + 1, 4)                     # a window every 4 frames
with torch.no_grad():
    p = video(torch.stack([movie[:, s:s + T] for s in starts])).softmax(1)

def segments(p, k, limit=0.6):
    """Consecutive windows sure of action k become a single event"""
    out = []
    for s, sure in zip(starts, p[:, k] > limit):
        if not sure: continue
        if out and s <= out[-1][1]: out[-1][1] = s + T
        else: out.append([s, s + T])
    return out

def iou(a, b):
    both = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return both / (a[1] - a[0] + b[1] - b[0] - both)

for k in (0, 1, 4):
    real = [q[:2] for q in truth if q[2] == k]
    if k == 4: real = [(real[0][0], real[-1][1])]
    for s in segments(p, k):
        print(f"{ACTIONS[k]:<10} frames {s[0]:>3}-{s[1]:<3} IoU {max(iou(s, q) for q in real):.2f}")
