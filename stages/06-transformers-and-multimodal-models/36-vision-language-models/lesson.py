"""Vision-language models: asking questions about a photo

You build a small model that looks at a photo and answers a question. Then you catch it answering without looking, and learn when to use a VLM and when not to.
https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-language-models
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

def visual_tokens(w, h, patch=14, merge=2):       # a common scheme: check your model
    side = patch * merge                                         # each token covers 28 x 28 pixels
    return math.ceil(w / side) * math.ceil(h / side)

for name, w, h in (("thumbnail", 448, 336), ("webcam", 1280, 720), ("photo", 4032, 3024),
                   ("scanned page", 2480, 3508)):
    print(f"{name:<13}{w:>5} x {h:<5}{visual_tokens(w, h):>7} tokens")

OBJECTS = ["plate", "fork", "cup", "knife"]
WORDS = ["is", "there", "a", "how", "many", "objects", "?", "yes", "no", "0", "1", "2", "3", "4"]
WORDS += OBJECTS
code = {w: i for i, w in enumerate(WORDS)}

r = (torch.arange(16) - 7.5) ** 2
r = (r[:, None] + r[None]).sqrt()
drawings = torch.zeros(4, 16, 16)
drawings[0] = ((r > 5) & (r < 7)).float()                        # plate: a ring
drawings[1, 2:14, 4:12:2] = 0.8                                  # fork: thin lines, one pixel wide
drawings[2, 4:12, 4:12] = 1.0                                    # cup: a full square
drawings[3, 2:14, 4:12] = 0.4                                    # knife: same shape, but solid

def tables(n, fork_with_plate=0.95):
    """Plate and cup by chance. Where there is a plate the cutlery is almost always a fork"""
    there = torch.rand(n, 4) < 0.5
    chance = torch.where(there[:, 0], fork_with_plate, 1 - fork_with_plate)
    some, fork = torch.rand(n) < 0.7, torch.rand(n) < chance
    there[:, 1], there[:, 3] = some & fork, some & ~fork
    photo = 0.1 * torch.randn(n, 32, 32)
    corner = torch.rand(n, 4).argsort(1)                         # which corner each object gets
    for k in range(4):
        for c in range(4):
            i, y, x = there[:, k] & (corner[:, k] == c), 16 * (c // 2), 16 * (c % 2)
            photo[i, y:y + 16, x:x + 16] += drawings[k]
    return photo, there

def ask(what):
    text = "how many objects ? ?" if what == "count" else f"is there a {what} ?"
    return torch.tensor([code[w] for w in text.split()])

photo, there = tables(5000)
plate, fork, knife = there[:, 0], there[:, 1], there[:, 3]
print(f"plate and fork {(plate & fork).float().mean():.0%} of the tables,",
      f"plate and knife {(plate & knife).float().mean():.0%}")
print("question:", ask("fork").tolist())

class TinyVLM(nn.Module):
    def __init__(self, shrink=1, d=96):
        super().__init__()
        self.shrink = shrink                                     # 2 = the photo is halved first
        side = 32 // shrink // 8                                 # patches of 8 x 8 pixels
        self.vision = nn.Sequential(nn.Linear(64, d), nn.GELU(), nn.Linear(d, d))
        self.where = nn.Parameter(torch.randn(side * side, d) * 0.02)
        self.projector = nn.Linear(d, d)                         # from photo to word vectors
        self.words = nn.Embedding(len(WORDS), d)
        self.order = nn.Parameter(torch.randn(5, d) * 0.02)
        block = nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True)
        self.language = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.next_word = nn.Linear(d, len(WORDS))

    def forward(self, photo, question):
        x = F.avg_pool2d(photo[:, None], self.shrink)
        pieces = F.unfold(x, 8, stride=8).transpose(1, 2)        # (photos, patches, 64)
        seen = self.projector(self.vision(pieces) + self.where)
        read = self.words(question) + self.order
        both = torch.cat([seen, read], 1)                        # the photo is read like words
        return self.next_word(self.language(both)[:, -1])        # what comes after the "?"

net = TinyVLM()
out = net(photo[:2], torch.stack([ask("fork"), ask("count")]))
print(f"{len(net.where)} visual tokens + 5 words, and a score for each of {out.shape[1]} words")

QUESTIONS = OBJECTS + ["count"]
ASK = torch.stack([ask(q) for q in QUESTIONS])

def answers(there, q):
    yes_no = torch.where(there.gather(1, q.clamp(max=3)[:, None])[:, 0], code["yes"], code["no"])
    return torch.where(q == 4, code["0"] + there.sum(1), yes_no)

def train(net, steps=800):
    torch.manual_seed(1)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(steps):
        photo, there = tables(128)
        q = torch.randint(0, 5, (128,))
        loss = F.cross_entropy(net(photo, ASK[q]), answers(there, q))
        opt.zero_grad(); loss.backward(); opt.step(); plan.step()
    return net.eval()

models = {"half photo": train(TinyVLM(shrink=2)), "full photo": train(TinyVLM(shrink=1))}

@torch.no_grad()
def right(net, photo, there, q):
    q = torch.full((len(photo),), q)
    return net(photo, ASK[q]).argmax(1) == answers(there, q)

torch.manual_seed(7)
usual = tables(3000)                                             # tables like those of training
for name, net in models.items():
    score = [f"{n} {right(net, *usual, q).float().mean():.0%}" for q, n in enumerate(QUESTIONS)]
    print(f"{name}, {len(net.where):>2} tokens:", "  ".join(score))

torch.manual_seed(8)
photo, there = tables(6000, fork_with_plate=0.5)                 # now the plate says nothing
plate, fork, cup, knife = there.T
groups = {"plate and fork": plate & fork, "plate and KNIFE": plate & knife,
          "KNIFE alone": ~plate & knife, "FORK, no plate": ~plate & fork,
          "no cutlery": ~fork & ~knife}
hits = {name: right(net, photo, there, 1) for name, net in models.items()}
print("is there a fork?" + "".join(f"{n:>13}" for n in models))
for g, i in groups.items():
    print(f"{g:<16}" + "".join(f"{hits[n][i].float().mean():>13.0%}" for n in models))

def monthly(photos, small, vlm, share):
    """All the photos through the small model, only a share through the large one"""
    return photos * (small + share * vlm)

million = 1_000_000
print(f"only the VLM:           {million * 0.002:>6,.0f} a month")
print(f"only the small model:   {monthly(million, 0.00002, 0, 0):>6,.0f} a month")
print(f"small + VLM on 3%:      {monthly(million, 0.00002, 0.002, 0.03):>6,.0f} a month")
