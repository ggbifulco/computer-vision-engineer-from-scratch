"""Data augmentation: teaching what does not matter

You have photos taken at noon and in production they arrive in the evening, tilted and cut off. Change the photos you have to prepare the model, without changing the right answer by mistake.
https://futureintelligence.space/academy/paths/computer-vision-engineer/image-augmentation
"""
import math, torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

SIZE = 24
NAMES = ["yield", "danger", "no entry", "priority"]
RED, WHITE, YELLOW = torch.tensor([[0.8, 0.1, 0.1], [0.9, 0.9, 0.9], [0.9, 0.75, 0.1]])

def sign(kind, light=1.0, angle=0.0, shift=0.0):
    """One road sign: `light` is how bright it is, `angle` how tilted, `shift` how far off centre"""
    yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    r = 7.5 + 1.5 * torch.rand(())
    cy, cx = SIZE / 2 - 0.5 + shift * (2 * torch.rand(2) - 1)
    a = math.radians(angle)
    dy, dx = (yy - cy) / r, (xx - cx) / r
    y, x = math.cos(a) * dy - math.sin(a) * dx, math.sin(a) * dy + math.cos(a) * dx
    v = -y if kind == 0 else y                                   # "yield" is "danger" upside down
    if kind < 2:
        shape, inner = (v < 0.8) & (v > 2.2 * x.abs() - 1), (v < 0.55) & (v > 2.2 * x.abs() - 0.5)
    elif kind == 2:
        shape, inner = x ** 2 + y ** 2 < 0.9, (y.abs() < 0.2) & (x.abs() < 0.65)
    else:
        shape, inner = x.abs() + y.abs() < 1, x.abs() + y.abs() < 0.6
    img = (0.2 + 0.6 * torch.rand(3))[:, None, None] * torch.ones(3, SIZE, SIZE)
    img = torch.where(shape, (WHITE if kind == 3 else RED)[:, None, None], img)
    img = torch.where(inner, (YELLOW if kind == 3 else WHITE)[:, None, None], img)
    return (img * light + 0.05 * torch.randn(3, SIZE, SIZE)).clamp(0, 1)

def album(n, **how):
    y = torch.randint(0, 4, (n,))
    return torch.stack([sign(k, **{name: f() for name, f in how.items()}) for k in y.tolist()]), y

def between(a, b):
    return lambda: (a + (b - a) * torch.rand(())).item()

X, y = album(400, light=between(0.9, 1.1))                       # noon, straight, centred
tests = {"as in training": album(400, light=between(0.9, 1.1)),
         "evening": album(400, light=between(0.06, 0.2)),
         "tilted": album(400, angle=lambda: 38 * (1 if torch.rand(()) > 0.5 else -1)),
         "off centre": album(400, shift=lambda: 5.0)}
print("training", tuple(X.shape), "| tests:", ", ".join(tests))

def network():
    return nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.BatchNorm2d(16), nn.ReLU(),
                         nn.Conv2d(16, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                         nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
                         nn.Flatten(), nn.Linear(64 * 9, 4))

def train(change=lambda x: x, epochs=40, seed=0):
    """`change` is applied to every batch: the network never sees the same photo twice"""
    torch.manual_seed(seed)
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.01)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(50):
            loss = F.cross_entropy(net(change(X[i])), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def report(net):
    return [(net(a).argmax(1) == b).float().mean().item() for a, b in tests.values()]

print("                " + "  ".join(f"{name:>14}" for name in tests))
print("no augmentation " + "  ".join(f"{v:14.0%}" for v in report(train())))

def light(x):
    """Each photo gets its own brightness and contrast"""
    n = len(x)
    gain = torch.empty(n, 1, 1, 1).uniform_(0.08, 1.2)
    bias = torch.empty(n, 1, 1, 1).uniform_(-0.05, 0.1)
    return (x * gain + bias + 0.03 * torch.randn_like(x)).clamp(0, 1)

def move(x, degrees=0.0, pixels=0.0):
    """Rotate and shift. For each new pixel: where do you come from?"""
    n = len(x)
    a = torch.empty(n).uniform_(-degrees, degrees) * math.pi / 180
    t = torch.empty(n, 2).uniform_(-pixels, pixels) * 2 / SIZE   # the side goes from -1 to 1
    matrix = torch.stack([torch.stack([a.cos(), -a.sin(), t[:, 0]], 1),
                          torch.stack([a.sin(), a.cos(), t[:, 1]], 1)], 1)
    where = F.affine_grid(matrix, x.shape, align_corners=False)
    return F.grid_sample(x, where, padding_mode="border", align_corners=False)

turn = lambda x: move(x, degrees=45)
shift = lambda x: move(x, pixels=5)
print(light(X[:8]).shape, turn(X[:8]).shape, shift(X[:8]).shape)

def table(recipes):
    for name, change in recipes.items():
        print(f"{name:<16}" + "  ".join(f"{v:14.0%}" for v in report(train(change))))

everything = lambda x: light(move(x, degrees=45, pixels=5))
table({"light": light, "turn": turn, "shift": shift, "everything": everything})
print("everything, 4x  " + "  ".join(f"{v:14.0%}" for v in report(train(everything, epochs=160))))

upside_down = lambda x: torch.where(torch.rand(len(x), 1, 1, 1) < 0.5, x.flip(2), x)
net = train(upside_down)
images, labels = tests["as in training"]
with torch.no_grad():
    guess = net(images).argmax(1)
for k, name in enumerate(NAMES):
    print(f"{name:<9} right {(guess[labels == k] == k).float().mean():.0%}")

def flip(img, boxes):
    """Mirror left and right; boxes are x1, y1, x2, y2"""
    side = img.shape[2]
    x1, y1, x2, y2 = boxes.unbind(1)
    return img.flip(2), torch.stack([side - x2, y1, side - x1, y2], 1)

def crop(img, boxes, top, left, h, w, visible=0.3):
    """Cut a rectangle; drop the objects of which too little is left"""
    area = lambda b: (b[:, 2] - b[:, 0]).clamp(0) * (b[:, 3] - b[:, 1]).clamp(0)
    moved = boxes - torch.tensor([left, top, left, top])
    cut = torch.stack([moved[:, 0].clamp(0, w), moved[:, 1].clamp(0, h),
                       moved[:, 2].clamp(0, w), moved[:, 3].clamp(0, h)], 1)
    return img[:, top:top + h, left:left + w], cut[area(cut) / area(boxes) >= visible]

street = torch.full((3, 100, 160), 0.2)
boxes = torch.tensor([[20, 30, 50, 60], [120, 10, 150, 40]])
for x1, y1, x2, y2 in boxes.tolist():
    street[:, y1:y2, x1:x2] = 0.9

def bright_share(img, boxes):
    """How much of each box is really covered by the object"""
    return [round((img[0, b[1]:b[3], b[0]:b[2]] > 0.5).float().mean().item(), 2)
            for b in boxes.tolist()]

print("flip with its boxes  ", bright_share(*flip(street, boxes)))
print("flip, boxes forgotten", bright_share(street.flip(2), boxes))
img, kept = crop(street, boxes, 0, 0, 100, 125)
print("crop: from", len(boxes), "boxes to", len(kept), "| covered", bright_share(img, kept))

def mixup(x, y, strength=0.4):
    """Blend each photo with another one, and their answers in the same proportion"""
    share = torch.distributions.Beta(strength, strength).sample().item()
    other = torch.randperm(len(x))
    target = F.one_hot(y, 4).float()
    return share * x + (1 - share) * x[other], share * target + (1 - share) * target[other]

torch.manual_seed(1)
mixed, target = mixup(X[:4], y[:4])
print("answers", [NAMES[k] for k in y[:4]])
print(target.numpy().round(2))
