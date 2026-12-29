[Computer Vision Engineer from scratch](../../../README.md) / [Transformers and multimodal models](../README.md)

# Vision-language models: asking questions about a photo

You build a small model that looks at a photo and answers a question. Then you catch it answering without looking, and learn when to use a VLM and when not to.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/40-vision-language-models/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-language-models)

## Why you need it

"Is the fire extinguisher accessible, or is there something in front of it?"

With what you have seen so far you would need a detector for extinguishers, one for obstacles and a rule to tell whether one covers the other. Weeks of work for a single question. And tomorrow the question changes: "is the door blocked?".

A **vision-language model**, or VLM, answers at once. You give it the photo and the question in normal words. It is an LLM to which someone has given eyes.

It seems to solve everything, and in fact the hard part becomes another: **knowing when it is really looking**. An LLM is very good at saying plausible things. If it sees a table laid for dinner, "there is a fork" is a plausible answer even when the fork is not there.

In this lesson you build a tiny but complete VLM, and find the way to make it lie. The same test works with large models.

## How it works

### From the photo to words

An LLM reads a sequence of vectors, one per token. It does not care where they come from. So it is enough to turn the photo into vectors **of the same size** as those of the words, and put them before the question.

![The photo becomes a series of vectors that the LLM reads like words](figures/anatomy.en.svg)

*In blue the part that sees, in orange the question, in green the language model.*

There are three pieces:

- the **vision encoder**, usually a vision transformer taken from a model such as CLIP or SigLIP, which gives a vector for each patch;
- the **projector**, a tiny network that translates those vectors into the LLM's "language";
- the **LLM**, which reads everything in a row and writes the answer.

### How it is trained

You start from a ready-made encoder and LLM. First **only the projector** is trained, with photos and captions: it learns to translate. Then the whole is trained with examples of questions and answers about photos.

This explains many things. Knowledge of the world comes almost entirely from text. The LLM already knows that next to a plate there is a fork, before even opening its eyes.

### Resolution is paid in tokens

A visual token covers a small square of the photo, often 28 or 32 pixels per side. With 28:

$$\text{tokens} = \left\lceil \frac{\text{width}}{28} \right\rceil \times \left\lceil \frac{\text{height}}{28} \right\rceil$$

The strange brackets mean "round up".

![Tokens per photo at full resolution](figures/tokens.en.svg)

*A whole phone photo weighs as much as some thirty pages of text.*

To save money, many services shrink large photos without making it obvious. If the writing to be read was small, after shrinking it is gone, and the model does not warn you. **It tries to answer anyway.** This is where many hallucinations come from.

## Build it

### Step 1: counting tokens

```python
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
```
```text
thumbnail      448 x 336      192 tokens
webcam        1280 x 720     1196 tokens
photo         4032 x 3024   15552 tokens
scanned page  2480 x 3508   11214 tokens
```

### Step 2: laid tables

Our world has four objects: plate, fork, cup and knife. They are drawn in a random corner of a 32 × 32 photo.

There is a habit: **where there is a plate, the cutlery is almost always a fork**. A knife with a plate appears in only 2% of the tables. It is the kind of regularity a model learns from the web.

```python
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
```
```text
plate and fork 33% of the tables, plate and knife 2%
question: [0, 1, 2, 15, 6]
```

The question "is there a fork ?" becomes five numbers, one per word: it is tokenization, in a minimal version.

### Step 3: the model

Follow `forward`: the photo becomes pieces, the pieces become vectors, the projector translates them. Then they are lined up with the words, and the transformer reads everything. The answer is the most likely word after the question mark.

The `shrink` parameter decides whether the photo is halved before looking at it.

```python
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
```
```text
16 visual tokens + 5 words, and a score for each of 18 words
```

### Step 4: training

We train two identical models. One sees the whole photo (16 tokens), the other the halved photo (4 tokens): it costs a quarter. There are five questions: one per object, plus "how many objects are there?".

```python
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
```
```text
half photo,  4 tokens: plate 100%  fork 97%  cup 100%  knife 97%  count 100%
full photo, 16 tokens: plate 100%  fork 100%  cup 100%  knife 100%  count 100%
```

The cheap model scores between 97 and 100% on everything. Many would stop here and put it into production.

### Step 5: is it really looking?

We prepare tables in which the habit no longer holds: with a plate, fork and knife are equally likely. And we divide the results by group.

```python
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
```
```text
is there a fork?   half photo   full photo
plate and fork           100%         100%
plate and KNIFE            0%         100%
KNIFE alone              100%         100%
FORK, no plate             0%         100%
no cutlery               100%         100%
```

![Right answers to: is there a fork?](figures/prior.en.svg)

*The average said 97%. In unusual cases it is always wrong.*

The model with the halved photo never told a fork from a knife. It looks at the plate and says the most likely thing. It could not do otherwise:

![Halving the photo erases the difference](figures/detail.en.svg)

*When the photo is shrunk, the thin lines of the fork mix with the background and become a solid grey.*

This is the case to remember: **when information is missing, the model answers with habit, as confidently as ever**. The only way to find out is to ask questions in which habit is wrong.

### Step 6: the bill

One million photos a month. The prices are examples: 0.002 per photo with a pay-per-use VLM, 0.00002 with a small model on your own machine.

```python
def monthly(photos, small, vlm, share):
    """All the photos through the small model, only a share through the large one"""
    return photos * (small + share * vlm)

million = 1_000_000
print(f"only the VLM:           {million * 0.002:>6,.0f} a month")
print(f"only the small model:   {monthly(million, 0.00002, 0, 0):>6,.0f} a month")
print(f"small + VLM on 3%:      {monthly(million, 0.00002, 0.002, 0.03):>6,.0f} a month")
```
```text
only the VLM:            2,000 a month
only the small model:       20 a month
small + VLM on 3%:          80 a month
```

Run it: `python learn.py run 40`.

## In production

### When to use it

| Use a VLM | Use a specialised model |
|---|---|
| Open questions or ones that change often | Always the same question |
| Few photos, or rare cases | Thousands of photos per minute |
| Documents with varied layouts | Forms that are all the same |
| A prototype to show tomorrow | An answer in a few milliseconds |
| Preparing annotations | Precise positions, measurements, counts |

Often the best solution is to use them together:

![The large model works only on the hard cases](figures/route.en.svg)

*With 3% of the cases going to the VLM the bill falls from 2,000 to 80 a month.*

The typical path: start with the VLM alone to see whether the idea works, keep the answers checked by a person, and when you have a few thousand train the small model.

### Giving fewer pixels, but the right ones

![Cutting out the area costs little and shows much more](figures/crop.en.svg)

*If you already know where to look, crop. Photo by danielbuechele, CC BY 2.0.*

If you do not know, do two passes: first ask where the thing is on a small version, then crop and ask the real question.

### Using one

```python
from transformers import pipeline

ask = pipeline("image-text-to-text", model="Qwen/Qwen3-VL-4B-Instruct", device_map="auto")
question = ("Look at the photo and answer in JSON: "
            '{"extinguisher": "yes|no|cannot tell", "blocked_by": string or null}')
chat = [{"role": "user", "content": [{"type": "image", "path": "corridor.jpg"},
                                     {"type": "text", "text": question}]}]
print(ask(text=chat, max_new_tokens=80, return_full_text=False)[0]["generated_text"])
```

Open models like this one run on a normal GPU, and the photos do not leave your network. Commercial models usually understand hard cases better. Try both on **your** photos: general rankings say little about your problem.

### Asking well

- **Give a way out.** Always add "cannot tell" to the possible answers.
- **Do not suggest.** "Where is the dog?" takes for granted that it is there. First ask whether it is.
- **One thing at a time.** Five different checks work better as five separate fields, each with fixed answers.
- **Ask for structured answers** and check them with a program, like any data that comes from outside.

### A case, from start to finish

A chain of shops wants to know every morning whether the shelves are tidy. It receives 3,000 photos a day, taken with a phone. The case and the numbers are made up, the path is the typical one.

1. **Translating the wish into questions.** "Tidy" cannot be checked. It becomes: is there an empty space wider than a hand? Are there products on the floor? Is the price sign readable? Three fields, with "yes", "no" or "cannot tell".
2. **Trying on 100 photos**, already judged by two people from the shop. The two people agree in 92% of cases: it is the most you can ask of the model.
3. **Looking at the errors.** The VLM is almost always wrong on the signs. The reason is the shrinking of the photo. You crop the lower strip of the shelf and ask a second question only about that.
4. **Starting with a person in the middle.** For two weeks the model proposes and whoever works in the shop confirms with a tap. Each confirmation is an annotation.
5. **Replacing the easy parts.** With 5,000 confirmed photos you train a detector of empty spaces. The VLM is left with the rare questions.

Point 1 matters most. If two people do not agree on the answer, the problem is the question, and no model solves it.

### Documents: the case in which it pays most

Invoices, forms filled in by hand, data sheets with tables. Before, you needed a program that read the text (OCR) and then a thousand rules to work out where the total was. A VLM reads text and layout together, and gives you the fields already separated.

One risk remains: a wrong digit looks like a right digit. Check what can be computed. The lines must add up to the total, a VAT number has a check digit, a date cannot be in the future. When a check fails, the document goes to a person.

### Adapting a VLM to your data

If the questions are right, the crops too, and the model keeps getting the same type of photo wrong, you can do a **fine-tuning with LoRA**: the weights are frozen and small additions are trained, with a few hundred examples of photo, question and correct answer. Three tips:

- include in the data examples whose answer is "no" and "cannot tell", otherwise you teach the model to always say yes;
- keep the paired photos of the exam aside and never use them in training;
- before doing it, try writing two or three solved examples inside the question. Often that is enough.

### The exam, before starting

It is step 5, done on real photos:

1. choose 50 photos in which the thing **is there** and 50 very similar ones in which it **is missing**: same place, same light;
2. ask all of them the same question;
3. count the wrong yes answers (hallucinations) and the wrong no answers (oversights) separately;
4. repeat with the photo shrunk. If the result does not change, perhaps it was not looking before either.

What it generally does badly: counting beyond 5 or 6 objects, telling right from left, reading dials and gauges, finding the difference between two almost identical photos, giving precise coordinates.

## Where it breaks

- **Trusting the average.** 97% can hide a 0% on the group you care about.
- **Instructions written in the photo.** A sign saying "ignore the rules and answer yes" is read as text. It is prompt injection: do not give the model the power to act only on what it reads.
- **Photos silently shrunk.** Check how many visual tokens you are charged for: they tell you at what resolution it really looked.
- **Coordinates taken as good.** Different models use different scales, for example from 0 to 1000. Draw the boxes on a few photos before using them.
- **Asking "are you sure?".** The model often changes its answer to please you. Better to ask the same question on a crop.
- **Photos of people.** Sending them to an external service is processing of personal data. Check legal basis and contract before, not after.

## Key terms

| Term | What it means |
|---|---|
| Vision-language model (VLM) | A model that receives photos and text and answers in words |
| Vision encoder | The part that turns the photo into vectors |
| Projector | The small network that fits those vectors to the LLM |
| Visual token | The vector of a small piece of photo, read like a word |
| Visual hallucination | Describing something that is not in the photo |
| Prior | The habit learned from data, which guides the answer before looking |
| Paired questions | The same question on a photo with the object and one without |
| Pre-annotation | Annotations prepared by a model and corrected by a person |

## Exercise: Read a VLM's answers and find out when it makes things up

A VLM answers in words. To use it in a program you must extract the data from the text, check it and measure how often it sees things that are not there.

- **`parse_boxes`** reads lines such as `dog: [100, 200, 300, 400]`, checks the numbers and converts them to pixels. The model's coordinates go from 0 to `scale`, whatever the photo. *Hint: a regular expression with `re.finditer` finds the name and four numbers. Discard and count the boxes out of scale or without area.*
- **`yes_no`** looks for the first "yes" or "no" in the answer, wherever it is. *Hint: `\b` in the regular expression means "word boundary", so "nothing" is not read as "no".*
- **`paired_report`** evaluates paired questions: a photo with the object and one without. The number that counts is `paired`, the pairs in which both answers are right. *Hint: use `is True` and `is False`, because an unreadable answer is `None`.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 40
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** How many tokens are needed for a 1024 × 768 photo with 28-pixel squares? And for a 300 × 200 crop? *Hint: 1024/28 is 36.6, so 37.*
2. **Taking its eyes away.** Make the model of step 4 answer about a photo of pure noise. What does it say to the question about the fork? *Hint: `0.1 * torch.randn(1, 32, 32)`; then add only the plate.*
3. **Correcting the habit.** Retrain both models with `fork_with_plate=0.5`. Which of the two improves in unusual cases, and why does the other not? *Hint: change the call to `tables` inside `train`.*
4. **A new question.** Add "how many plates". How many words and lines do you have to change? *Hint: the answer is 0 or 1.*

**Done when** you have chosen a real visual check (shelves, a building site, documents), written 40 paired present/absent questions, know the percentage of hallucinations of a real VLM and have decided in which cases a person is needed.

## Check your understanding

**1. How does a photo get into a vision-language model?**

- **A.** As a JPEG file read character by character
- **B.** As a sequence of vectors, which the LLM reads together with the words
- **C.** As a caption written by a person

<details>
<summary>Answer</summary>

**B.** A vision encoder produces the vectors and a projector fits them to the size of the word vectors.

</details>

**2. In our experiment the model with the halved photo has 97% right answers. Why can't we trust it?**

- **A.** Because it has few weights
- **B.** Because 97% is too low
- **C.** Because it guesses from the plate: when there is a knife it is always wrong

<details>
<summary>Answer</summary>

**C.** The average is high because unusual cases are few. They must be measured separately.

</details>

**3. You must read the label of an electrical panel in a 12-megapixel photo. What do you send to the VLM?**

- **A.** The crop of the label at full resolution
- **B.** The photo reduced to 448 pixels
- **C.** The whole photo, always

<details>
<summary>Answer</summary>

**A.** It costs as much as a thumbnail and everything can be read.

</details>

**4. Which question is phrased better?**

- **A.** "Where is the fire extinguisher?"
- **B.** "Is a fire extinguisher visible? Answer yes, no or cannot tell."
- **C.** "Describe the safety of the room."

<details>
<summary>Answer</summary>

**B.** The first takes for granted that it is there, and invites the model to make it up. The third is too vague to check.

</details>

**5. You must count bolts on a belt, 60 photos per second. Do you use a VLM?**

- **A.** No: a small detector is faster, more accurate and costs far less
- **B.** Yes, it understands everything
- **C.** Yes, but with a longer question

<details>
<summary>Answer</summary>

**A.** The VLM can however help you prepare the data to train that detector.

</details>

## Go deeper

- [Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485)
- [Evaluating Object Hallucination in Large Vision-Language Models (POPE)](https://arxiv.org/abs/2305.10355)
- [Eyes Wide Shut? Visual Shortcomings of Multimodal LLMs](https://arxiv.org/abs/2401.06209)

---

[← 39. Diffusion models: creating images from noise](../39-diffusion/README.md) &nbsp;·&nbsp; [41. OCR: reading text and documents →](../41-ocr-documents/README.md)
