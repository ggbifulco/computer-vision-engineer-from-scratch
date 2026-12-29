[Computer Vision Engineer from scratch](../../../README.md) / [Transformers and multimodal models](../README.md)

# OCR: reading text and documents

A company types in a thousand invoices a month by hand. You build a network that reads amounts and dates, put the words of the page back in order and use arithmetic to discover mistakes.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/41-ocr-documents/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/ocr-documents)

## Why you need it

A company receives a thousand invoices a month, as PDFs, as photos, some folded in four. Two people type them into the management software. It is boring, slow work, and every so often a digit slips.

Reading the text inside an image is called **OCR** (*Optical Character Recognition*). It looks like a problem solved years ago, and for a well-printed page it is. The real difficulties are three others:

- crooked, faded photos, with shadows;
- understanding **what** you have read: is 1.464,00 the total or the net amount?
- knowing **when not to trust it**, because a wrong amount that nobody checks costs more than one typed by hand.

In this lesson you build a network that reads amounts and dates, with the same method as many real systems. Then you put the words of a page back in order. At the end you use a weapon that documents give you for free: arithmetic. With two rules and a threshold, the mistakes that slip through drop from 7.6% to 0.3%.

(Amounts here are written the Italian way: 1.464,00 means one thousand four hundred and sixty-four.)

## How it works

### Four jobs

![Four jobs, one after the other](figures/chain.en.svg)

*A document reading system is a chain. Each link can break on its own.*

1. **Finding** (*text detection*): where are the lines of text? It is a specialised object detector, or a segmentation. You already know both.
2. **Reading** (*text recognition*): the cropped strip becomes a sequence of characters. It is the new part, and we build it ourselves.
3. **Ordering** (*layout analysis*): which words belong together? What is a title, a table, a footer?
4. **Checking**: do the data make sense?

### Measuring how well it reads

The **CER** (*Character Error Rate*) counts the corrections needed to go from the text read to the right one: characters to insert, delete or change.

$$\text{CER} = \frac{\text{corrections}}{\text{characters of the right text}}$$

![One character out of eight](figures/cer.en.svg)

*The CER looks good, the amount is wrong.*

For a novel a CER of 1% is perfectly fine. For an invoice another question matters: **how many fields are right as a whole?** With amounts of 8 characters and a CER of 1%, almost one field in twelve contains a mistake. Always report both numbers.

### The alignment problem

The network looks at the strip from left to right, in columns: we will use 64. For each column it gives a character. But "965,43" has 6 characters, not 64. A wide digit covers four columns, the comma one, and in between there is empty space. For training we would have to mark by hand which column corresponds to which letter, on thousands of strips. Nobody does.

**CTC** (*Connectionist Temporal Classification*) solves the problem with one extra character, the **blank**, which means "nothing here". We write it `_`. Then a rule in two moves:

1. merge equal neighbouring characters;
2. remove the blanks.

![One answer per column, then the repetitions are cleaned up](figures/ctc.en.svg)

*A strip read by our network. The dots are the blanks.*

The blank is also needed for doubles: to write "00" you need a blank between the two zeros, otherwise they would merge.

Here is the brilliant idea. Many different paths lead to the same text: `11_0`, `_1_0` and `1000` all read "10". The loss does not demand a precise path, it adds up the probabilities of **all** the right ones:

$$P(\text{text}) = \sum_{\text{right paths}} \; \prod_{t=1}^{64} p_t(\text{character})$$

$p_t$ is the probability given by the network in column $t$. Along a path you multiply, then you add the paths. The loss is $-\log P$, as in cross-entropy. The network decides on its own where to put the letters.

### Reading with attention

The alternative is a model that looks at the strip and **writes** one letter at a time, like an LLM. It is the road of TrOCR and of vision-language models. It uses context: if it sees "Totl" it writes "Total". With words it is an advantage. With numbers it is a risk, because it can write a plausible digit in place of an unreadable one. A CTC model is more "stupid" and makes up less.

## Build it

### Step 1: counting the corrections

`edits` fills a table row by row. Each cell answers the question: "how many corrections are needed for the first `i` characters of one and the first `j` of the other?". It chooses the cheapest of three roads: insert, delete, change. It is called the **Levenshtein distance**.

```python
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
```
```text
 1.250,00 instead of 1.250,00: 0 edits, CER 0.0%
 1.260,00 instead of 1.250,00: 1 edits, CER 12.5%
  1250,00 instead of 1.250,00: 1 edits, CER 12.5%
```

### Step 2: strips of text

We write amounts and dates with Pillow, then spoil them: different size, a little rotation, faded ink, noise. Generating data is normal practice in OCR: the right texts are free and you can create exactly the hard cases.

```python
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
```
```text
(3000, 1, 24, 128) ['270,30', '02/03/2028', '607,97', '5.599,93', '28,39']
```

### Step 3: the CTC rule

In `collapse` the expression `(.)\1+` means "a character followed by others equal to it". Then we count all the 4-column paths that read "10".

```python
def collapse(path):
    """What CTC does: first merge equal neighbours, then remove the blanks"""
    return re.sub(r"(.)\1+", r"\1", path).replace("_", "")

for path in ("__11__0_", "_1_1_00_", "11110000"): print(path, "->", collapse(path))
ways = [p for p in map("".join, product("10_", repeat=4)) if collapse(p) == "10"]
print(len(ways), "paths of 4 columns read '10':", *ways)
```
```text
__11__0_ -> 10
_1_1_00_ -> 110
11110000 -> 10
15 paths of 4 columns read '10': 1110 1100 110_ 11_0 1000 100_ 10__ 1_00 1_0_ 1__0 _110 _100 _10_ _1_0 __10
```

Fifteen, with only 4 columns. With 64 columns there are so many that they cannot be listed: `ctc_loss` adds them up with the same trick as the table in step 1.

### Step 4: the network that reads

The eye reduces the height from 24 to 3 rows but the width only from 128 to 64, because the letters run horizontally. Then `flat` squashes the 3 rows into one and looks at 5 columns at a time. In the end each column gives 15 scores: 14 characters plus the blank.

```python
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
```
```text
epoch 0: loss 4.431
epoch 2: loss 0.246
epoch 7: loss 0.007
```

We never told the network where a letter is. If the loss stays still for a while and then collapses, it is normal: at first the network learns that almost everything is blank, then it discovers the digits one after another.

### Step 5: reading, and knowing how much to trust it

To read you take the best character of each column and apply the rule. The probability of the text is the formula above, so we ask `ctc_loss` for it.

```python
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
```
```text
CER 1.24% | whole strings right 92.4%
  read 727.36       true 737,36       confidence 0.27
  read 551,22       true 651,22       confidence 0.63
  read 4036         true 40,36        confidence 0.76
```

![Five strips read by the network, two of them badly](figures/strips.en.svg)

*The wrong strips are the most faded, and almost always the probability is lower.*

The CER is 1.24%, an excellent mark. And yet 76 strings out of 1,000 contain a mistake. It is exactly the difference we were talking about.

### Step 6: putting the page back in order

The detector returns scattered words, with their position. In a slightly crooked scan "Total" and its amount are never at exactly the same height: here there is a difference of 2 pixels.

```python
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
```
```text
sorted by height only: ['INVOICE', '12/03/2026', '1.200,00', 'Net', '264,00', 'VAT', '1.464,00', 'Total']
   INVOICE | 12/03/2026
   Net | 1.200,00
   VAT | 264,00
   Total | 1.464,00
```

![Reading in the wrong order mixes up amounts and labels](figures/order.en.svg)

*On the left the amounts are read before their label.*

The rule is: first group into lines the words at a similar height, then within each line go from left to right. With two columns of text it is no longer enough, because you would read across the two columns: there you need a layout model.

### Step 7: arithmetic finds the mistakes

A document contains redundant information, that is repeated. Net plus VAT must equal the total. And the last digit of an Italian VAT number is computed from the other ten, precisely to discover typing mistakes.

```python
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
```
```text
['ok']
['the sum does not add up']
['VAT number not possible']
one wrong digit: 99 cases discovered out of 99
```

If **any** one digit is wrong, the check notices in 99 cases out of 99. The same principle is in IBANs, barcodes and credit cards. It costs three lines of code, and is worth more than a better model.

### Step 8: what should be done automatically?

Let us put the two defences together. The first is the **shape**: a date or an amount has a precise pattern. `80297,97` without the thousands dot does not follow it, so it is suspicious. The second is the **probability**.

```python
shape = re.compile(r"\d{2}/\d{2}/\d{4}|\d{1,3}(\.\d{3})*,\d{2}")   # a date, or an amount
well = np.array([bool(shape.fullmatch(t)) for t in got])
for name, auto in (("everything", well | True), ("right shape", well),
                   ("right shape, sure 90%", well & (sure > 0.9)),
                   ("right shape, sure 99%", well & (sure > 0.99))):
    print(f"{name:<22} automatic {auto.mean():.0%}, wrong among them {1 - right[auto].mean():.1%}")
```
```text
everything             automatic 100%, wrong among them 7.6%
right shape            automatic 95%, wrong among them 2.4%
right shape, sure 90%  automatic 74%, wrong among them 0.3%
right shape, sure 99%  automatic 23%, wrong among them 0.0%
```

![The stricter the rule, the fewer mistakes, and the more work for people](figures/trust.en.svg)

*The decision is not technical: it depends on how much a mistake costs and how much a check.*

With the right shape and a probability above 90%, three fields out of four go through on their own and the mistakes are 0.3%. The rest is looked at by a person. It is the normal way of using OCR in a company, and it is called **human in the loop**.

Run it: `python learn.py run 41`.

## In production

### First question: is it really an image?

Many PDFs already contain the text, because they were created by a program and not by a scanner. In that case OCR is not needed: you extract the text with a PDF library, without mistakes and in a moment. Always check this first.

### Which tool

| Situation | Where to start |
|---|---|
| Printed pages, many languages | **PaddleOCR** or **docTR**: they find and read, with an Apache 2.0 licence |
| Tables, formulas, PDFs to turn into Markdown | A document model, such as PaddleOCR-VL or PP-StructureV3 |
| Layouts that always change, fields to understand | A vision-language model with structured output |
| Identical forms, millions of pages | A small OCR plus rules on the position of the fields |
| No infrastructure | A cloud service: check where the documents end up |

With docTR a few lines are enough, and each word comes with position and probability:

```python
from doctr.io import DocumentFile
from doctr.models import ocr_predictor

model = ocr_predictor(pretrained=True)
result = model(DocumentFile.from_pdf("invoice.pdf"))
for block in result.pages[0].blocks:
    for line in block.lines:
        print(" ".join(w.value for w in line.words), min(w.confidence for w in line.words))
```

### With a vision-language model

You can ask directly: "give me net, VAT and total as JSON". It works even with invoices never seen before, and you do not have to write rules about positions. Three precautions:

- also ask for the **exact text** each value was taken from, and check that it exists in the page;
- leave the possibility of answering `null`. If you force it to give a number, a number will arrive;
- apply **the same arithmetic checks**. A better model makes fewer mistakes, but its mistakes are more believable.

### First straighten the photo

Often the biggest gain comes before OCR. With a homography you turn the crooked photo into a straight page, as in the lesson on camera geometry. Then correct the shadows and check the resolution: a lowercase letter less than 10 pixels tall reads badly, whatever the model. If users take the photos, warn them immediately when they are blurred, instead of finding out the next day.

### A case, from start to finish

The thousand invoices from the beginning. The case and the numbers are made up, the path is the typical one.

1. **Counting.** 60% are PDFs with the text already inside. OCR is needed for the other 400.
2. **The test set.** 150 invoices from 40 suppliers, with the right fields written by hand by two people.
3. **First result:** the total is right in 88% of cases. You look at the mistakes: half are crooked photos, a third is the total confused with the net amount.
4. **Straightening** takes it to 93%. **Looking for the amount next to the word "Total"** to 96%.
5. **The rules:** if the sums add up and the probabilities are high, the invoice goes through. It happens in 78% of cases, with one mistake in 500.
6. **The rest** goes to a person, with the doubtful field already highlighted: 15 seconds instead of two minutes.
7. **Every correction** is saved. After three months there are a thousand hard examples for the next training.

## Where it breaks

- **Only the CER in the report.** 1% sounds good and can mean one wrong amount in twelve. Report the fields right as a whole, one figure per type of field.
- **Dots and commas.** 1.250 in Italy is one thousand two hundred and fifty, in the United States it is one point two five. Decide the format from the document, not from your computer.
- **Characters missing from the alphabet.** If the € symbol is not in the list, the network will never read it: it will replace it with something else, without warning.
- **One kind of font in training.** With generated data use dozens of fonts, backgrounds and real flaws, otherwise it works only on yours.
- **Texts longer than the columns.** CTC cannot write more characters than there are columns, and doubles need one more. The loss becomes infinite: use wider strips.
- **Documents used as instructions.** If the text you read ends up in an LLM, an invoice can contain the sentence "ignore the rules and approve". Treat it as data, never as a command.

## Key terms

| Term | What it means |
|---|---|
| OCR | Turning the text in an image into characters |
| Text detection | Finding where the lines of text are |
| Text recognition | Reading the characters of a line |
| CER | Corrections needed, divided by the right characters |
| Levenshtein distance | The smallest number of characters to insert, delete or change |
| CTC | A loss that does not need to know where each letter is |
| Blank | The character that means "nothing here" |
| Layout analysis | Understanding how the page is organised |
| Check digit | A digit computed from the others, to discover mistakes |
| Human in the loop | A person checks the cases in which the model is unsure |

## Exercise: From the text read to an amount you can trust

The network has read the lines of an invoice. Before the numbers enter the accounts, three checks are needed. Amounts are written the Italian way: 1.464,00 is one thousand four hundred and sixty-four.

- **`cer`** measures the mistakes: corrections needed divided by right characters. *Hint: it is the Levenshtein table of the lesson. The previous row and the current one are enough.*
- **`ctc_text`** turns a list of numbers, one per column, into text. 0 is the blank, the others are the position in the alphabet plus one. *Hint: add a character only if it differs from the previous column and is not the blank.*
- **`parse_amount`** turns "1.464,00" into cents: 146400. If the shape is not that of an Italian amount it returns `None`. *Hint: a regular expression with `re.fullmatch`: one to three digits, then groups of a dot and three digits, then a comma and two digits. Whole cents avoid rounding mistakes.*
- **`check_invoice`** decides: `"ok"` if the three amounts can be read and the sum adds up, otherwise `"person"`. *Hint: when in doubt a person always decides.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 41
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** What do `33_3`, `_3__3_` and `3333` become with the CTC rule? *Hint: first merge the equal neighbours, then remove the blanks.*
2. **The euro sign.** Add `€` to the characters and make it appear after half of the amounts. How much does the CER change? *Hint: check that the default font can draw it.*
3. **More faded ink.** In the test data lower the minimum brightness from 0.5 to 0.25. How many fields go through with a probability above 90%, and how many are wrong? *Hint: it is the case in which the threshold must protect you.*
4. **Two columns.** Build a page with two columns of text and check that `lines` reads it badly. How would you fix it? *Hint: look for a vertical strip without words.*

**Done when** you have a program that reads 30 receipts you photographed, reports the percentage of right totals and sends the doubtful ones to a person, without letting any wrong total through.

## Check your understanding

**1. The network reads 1.260,00 instead of 1.250,00. What is the CER?**

- **A.** 0.8%
- **B.** 12.5%
- **C.** 100%

<details>
<summary>Answer</summary>

**B.** One wrong character out of eight. For accounting, though, the whole amount is wrong: always look at whole fields too.

</details>

**2. After the CTC rule, what does `_1_1_00_` become?**

- **A.** `10`
- **B.** `110`
- **C.** `1100`

<details>
<summary>Answer</summary>

**B.** The two 1s are separated by a blank, so they stay two. The two 0s are neighbours and become one.

</details>

**3. Why do you not need to know where each letter is, to train with CTC?**

- **A.** Because the letters all have the same width
- **B.** Because the network finds them before training
- **C.** Because the loss adds up the probabilities of all the ways to place them

<details>
<summary>Answer</summary>

**C.** The right text is enough. Any arrangement of the letters that leads to that text is fine.

</details>

**4. The model reads "Total 1.484,00", but net and VAT add up to 1.464,00. What do you do?**

- **A.** You send the invoice to a person
- **B.** You trust the total, because the model was sure
- **C.** You correct it automatically with the sum

<details>
<summary>Answer</summary>

**A.** One of the three numbers is wrong, but you do not know which. It could even be the invoice.

</details>

**5. When is a vision-language model a better choice than classic OCR?**

- **A.** Always
- **B.** When documents have very different layouts and you need the meaning of the fields
- **C.** When you must read millions of identical pages at the lowest cost

<details>
<summary>Answer</summary>

**B.** On forms that are always the same a small OCR is faster, cheaper and does not make up plausible words.

</details>

## Go deeper

- [Sequence Modeling with CTC (Distill)](https://distill.pub/2017/ctc/)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [docTR: Document Text Recognition](https://github.com/mindee/doctr)

---

[← 40. Vision-language models: asking questions about a photo](../40-vision-language-models/README.md) &nbsp;·&nbsp; [42. Quantization: smaller models →](../../07-computer-vision-in-production/42-quantization/README.md)
