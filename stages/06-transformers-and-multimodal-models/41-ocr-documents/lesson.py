"""OCR: reading text and documents

A company types in a thousand invoices a month by hand. You build a network that reads amounts and dates, put the words of the page back in order and use arithmetic to discover mistakes.
https://futureintelligence.space/academy/paths/computer-vision-engineer/ocr-documents
"""
import re
from itertools import product

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

def edits(a, b):
    """The fewest characters to insert, delete or change to go from a to b"""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        old, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            old, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, old + (x != y))
    return row[-1]

for read, true in (("1.250,00", "1.250,00"), ("1.260,00", "1.250,00"), ("1250,00", "1.250,00")):
    n = edits(read, true)
    print(f"{read:>9} instead of {true}: {n} edits, CER {n / len(true):.1%}")

LETTERS = "0123456789.,/-"
rng = np.random.default_rng(0)

def picture(text, size):
    """A strip 24 pixels high with the text, a bit crooked and dirty"""
    font = ImageFont.load_default(size)
    img = Image.new("L", (128, 24), 0)
    ImageDraw.Draw(img).text((rng.integers(2, 12), rng.integers(0, 4)), text, 255, font)
    img = np.asarray(img.rotate(rng.uniform(-2, 2), Image.BILINEAR), np.float32) / 255
    return img * rng.uniform(0.5, 1) + rng.normal(0, 0.15, img.shape)

def amount():
    n = rng.integers
    if rng.random() < 0.3: return f"{n(1, 29):02}/{n(1, 13):02}/20{n(20, 30)}"
    return f"{n(1, 10 ** n(1, 6)):,}".replace(",", ".") + f",{n(100):02}"

def strips(n):
    words = [amount() for _ in range(n)]
    x = np.stack([picture(w, rng.integers(14, 18)) for w in words])
    return torch.tensor(x, dtype=torch.float32)[:, None], words

X, words = strips(3000)
Xt, wt = strips(1000)
print(tuple(X.shape), words[:5])

def collapse(path):
    """What CTC does: first merge equal neighbours, then remove the blanks"""
    return re.sub(r"(.)\1+", r"\1", path).replace("_", "")

for path in ("__11__0_", "_1_1_00_", "11110000"): print(path, "->", collapse(path))
ways = [p for p in map("".join, product("10_", repeat=4)) if collapse(p) == "10"]
print(len(ways), "paths of 4 columns read '10':", *ways)

class Reader(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        def layer(i, o, size, step, pad):
            return nn.Sequential(nn.Conv2d(i, o, size, step, pad, bias=False), nn.BatchNorm2d(o),
                                 nn.ReLU())
        self.eye = nn.Sequential(layer(1, c, 3, 2, 1), layer(c, 2 * c, 3, (2, 1), 1),
                                 layer(2 * c, 2 * c, 3, (2, 1), 1))
        self.flat = layer(2 * c, 4 * c, (3, 5), 1, (0, 2))       # 3 rows become one
        self.last = nn.Conv2d(4 * c, len(LETTERS) + 1, 1)        # +1: the blank, number 0
    def forward(self, x):
        h = self.last(self.flat(self.eye(x)))                    # (n, 15, 1, 64)
        return h[:, :, 0].transpose(1, 2)                        # 64 columns, 15 scores each

def train(net, epochs=8):
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    codes = [torch.tensor([LETTERS.index(c) + 1 for c in w]) for w in words]
    for epoch in range(epochs):
        total = 0
        for i in torch.randperm(len(X)).split(32):
            out = net(X[i]).log_softmax(-1).transpose(0, 1)      # CTCLoss wants columns first
            goal = [codes[k] for k in i]
            loss = F.ctc_loss(out, torch.cat(goal), torch.full((len(i),), 64),
                              torch.tensor([len(g) for g in goal]))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(i) / len(X)
        if epoch in (0, 2, epochs - 1): print(f"epoch {epoch}: loss {total:.3f}")
    return net.eval()

net = train(Reader())

@torch.no_grad()
def read(x):
    """The text, and its probability: the sum over all the paths that read that way"""
    out, signs = net(x).log_softmax(-1), "_" + LETTERS
    texts = [collapse("".join(signs[k] for k in row)) for row in out.argmax(-1)]
    goal = torch.tensor([signs.index(c) for t in texts for c in t])
    loss = F.ctc_loss(out.transpose(0, 1), goal, torch.full((len(x),), 64),
                      torch.tensor([len(t) for t in texts]), reduction="none")
    return texts, (-loss).exp().numpy()

got, sure = read(Xt)
cer = sum(edits(g, w) for g, w in zip(got, wt)) / sum(map(len, wt))
right = np.array([g == w for g, w in zip(got, wt)])
print(f"CER {cer:.2%} | whole strings right {right.mean():.1%}")
for i in np.flatnonzero(~right)[:3]:
    print(f"  read {got[i]:<12} true {wt[i]:<12} confidence {sure[i]:.2f}")

page = [("Total", 40, 402), ("INVOICE", 40, 30), ("1.464,00", 480, 400),      # text, x, y
        ("12/03/2026", 480, 32), ("VAT", 40, 371), ("264,00", 480, 369),
        ("Net", 40, 341), ("1.200,00", 480, 340)]

def lines(words, gap=12):
    """Groups words with almost the same height, then sorts each line from left to right"""
    rows = []
    for w in sorted(words, key=lambda w: w[2]):
        if rows and w[2] - rows[-1][-1][2] < gap: rows[-1].append(w)
        else: rows.append([w])
    return [[w[0] for w in sorted(r, key=lambda w: w[1])] for r in rows]

print("sorted by height only:", [w[0] for w in sorted(page, key=lambda w: w[2])])
for row in lines(page): print("  ", " | ".join(row))

def vat_ok(code):
    """The last digit of an Italian VAT number depends on the first ten"""
    d = [int(c) for c in code]
    twice = [2 * x - 9 if x > 4 else 2 * x for x in d[1:10:2]]
    return len(d) == 11 and (sum(d[0:10:2]) + sum(twice) + d[10]) % 10 == 0

def check(net_, vat, total, code):
    cents = lambda s: int(re.sub(r"[.,]", "", s))
    problems = []
    if cents(net_) + cents(vat) != cents(total): problems.append("the sum does not add up")
    if not vat_ok(code): problems.append("VAT number not possible")
    return problems or ["ok"]

print(check("1.200,00", "264,00", "1.464,00", "12345678903"))
print(check("1.200,00", "264,00", "1.484,00", "12345678903"))
print(check("1.200,00", "264,00", "1.464,00", "12345618903"))
code = "12345678903"
wrong = [code[:i] + d + code[i + 1:] for i in range(11) for d in "0123456789" if d != code[i]]
print(f"one wrong digit: {sum(not vat_ok(w) for w in wrong)} cases discovered out of {len(wrong)}")

shape = re.compile(r"\d{2}/\d{2}/\d{4}|\d{1,3}(\.\d{3})*,\d{2}")   # a date, or an amount
well = np.array([bool(shape.fullmatch(t)) for t in got])
for name, auto in (("everything", well | True), ("right shape", well),
                   ("right shape, sure 90%", well & (sure > 0.9)),
                   ("right shape, sure 99%", well & (sure > 0.99))):
    print(f"{name:<22} automatic {auto.mean():.0%}, wrong among them {1 - right[auto].mean():.1%}")
