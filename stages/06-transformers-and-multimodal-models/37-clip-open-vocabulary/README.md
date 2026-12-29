[Computer Vision Engineer from scratch](../../../README.md) / [Transformers and multimodal models](../README.md)

# CLIP: recognising what you can describe

A classifier knows only the classes of its training. You build a model that compares photos and sentences, recognises a combination it never saw and can also say "none of these".

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/37-clip-open-vocabulary/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/clip-open-vocabulary)

## Why you need it

You have trained a classifier that recognises 12 products of a shop. It works well. On Monday the thirteenth product arrives, and you have to collect photos, label them and redo the training. On Tuesday three more arrive.

A person does not work like this. If I tell you "take the yellow box with the cross", you find it even if you have never seen it, because you know what yellow means and what cross means.

**CLIP**, released in 2021, brings this ability to a network. It does not learn a list of classes: it learns to **match photos and sentences**. A new class is a new sentence, and it works at once. People speak of *zero-shot* recognition, that is with zero examples, and of *open-vocabulary* models.

The same idea is useful for much more: searching for photos with words, cleaning datasets, finding objects from a description. And it is inside image generators and the models that answer questions about photos, which you will see shortly.

In this lesson you build a small CLIP and put it to the decisive test: recognising a yellow cross without ever having seen one.

## How it works

### Two readers, one space

CLIP is made of two networks. One reads photos, the other sentences. Each produces a vector, and the two vectors have the **same length**, so they can be compared.

![Two readers, one shared space](figures/encoders.en.svg)

*If photo and sentence say the same thing, the two vectors point in the same direction.*

The comparison is the **cosine** from the lesson on vectors: 1 if the direction is the same, 0 if they have nothing to do with each other. If all vectors have length 1, the dot product is enough.

### How it is trained

You need photo-caption pairs, and the web is full of them. You take a group of pairs and compare each photo with each sentence:

![Every photo with every caption: the diagonal must win](figures/matrix.en.svg)

*The similarities computed by the model you will build. The red circle and the yellow one are a little alike, as they should be.*

The real pairs are on the diagonal. Training wants high values there and low ones everywhere else. Read a row: "among these four sentences, which is the right one for this photo?". It is a classification, so cross-entropy is used. Then you read by columns: "among these photos, which is the right one for this sentence?". The final loss is the average of the two.

It is called **contrastive** learning: you learn from the contrast between right and wrong pairs. The wrong ones are free, they are the captions of the other photos. This is why large groups are needed: telling the right sentence among 4 is easy, among 30,000 you must understand the details.

### Where the pairs come from

The first CLIP saw 400 million pairs collected from the web: photos with the text that went with them. Nobody annotated them. They are captions written for other reasons, often imprecise ("my weekend at the lake"), and yet they are enough, because the errors are random while the real links repeat. The word "lake" appears with photos of lakes thousands of times, with photos of tractors almost never.

Its limits come from here too. It knows well what people talk about a lot on the web: animals, cities, food, household objects. It knows badly what nobody photographs and describes in public, such as the defects of a bearing or a hospital's X-rays. Before using it ask yourself: **would someone, on the internet, describe this photo with these words?** If the answer is no, expect weak results.

### The temperature

Cosines are between −1 and 1, and going through softmax they would give almost equal probabilities. First they are multiplied by a number:

$$\text{probability} = \text{softmax}(h \times \text{similarity})$$

![The same similarities, compared gently or strictly](figures/heat.en.svg)

*With a high h even a small difference becomes a clear choice.*

$h$ is the inverse of the **temperature**. The model learns it together with the rest.

### Classifying with words

When the model is ready, a classifier is built like this:

1. write a sentence for each class: "a photo of a dog", "a photo of a cat";
2. compute their vectors, just once;
3. for each photo compute the vector and choose the nearest sentence.

## Build it

### Step 1: the table of comparisons

Three photos and three texts with made-up vectors. `F.cross_entropy(table, arange(3))` says: the right answer for row 0 is column 0, for 1 it is 1, and so on.

```python
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

unit = lambda v: F.normalize(v, dim=-1)                          # length 1: only direction counts

photos = unit(torch.tensor([[0.9, 0.1, 0.2], [0.1, 1.0, 0.0], [0.2, 0.1, 0.8]]))
texts = unit(torch.tensor([[1.0, 0.0, 0.1], [0.0, 0.9, 0.2], [0.1, 0.0, 1.0]]))
table = photos @ texts.T                                         # each photo with each caption
print(table.numpy().round(2))
for heat in (1, 10):
    chance = (table * heat).softmax(1)[0]
    print(f"photo 1, scores x {heat:<2}: caption probabilities", chance.numpy().round(2))
print(f"loss {F.cross_entropy(table * 10, torch.arange(3)):.3f}")
```
```text
[[0.99 0.15 0.31]
 [0.1  0.97 0.01]
 [0.34 0.33 0.98]]
photo 1, scores x 1 : caption probabilities [0.51 0.22 0.26]
photo 1, scores x 10: caption probabilities [1. 0. 0.]
loss 0.002
```

The same similarities: multiplied by 1 the right sentence gets 51%, by 10 almost 100%.

### Step 2: photos and captions

Four colours and three shapes, that is twelve combinations. One, the **yellow cross**, will never appear in training. Note: the model will see other crosses and other yellow things, never the two together.

```python
COLOURS = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1), "yellow": (1, 1, 0)}
SHAPES = ["square", "circle", "cross"]
WORDS = {w: i for i, w in enumerate(["a", *COLOURS, *SHAPES])}
SIZE = 24
yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")

def draw(colour, shape):
    r = torch.randint(5, 8, ()).item()
    cy, cx = torch.randint(r, SIZE - r, (2,)).tolist()
    dy, dx = (yy - cy).abs(), (xx - cx).abs()
    where = {"square": (dy < r) & (dx < r), "circle": dy ** 2 + dx ** 2 < r * r,
             "cross": ((dy < 2) & (dx < r)) | ((dx < 2) & (dy < r))}[shape]
    ink = torch.tensor(COLOURS[colour]).float()[:, None, None]
    return torch.randn(3, SIZE, SIZE) * 0.15 + where * ink

def read(*words): return torch.tensor([WORDS[w] for w in ("a", *words)])

pairs = [(c, s) for c in COLOURS for s in SHAPES]
NEW = ("yellow", "cross")                                        # never shown in training
seen = [p for p in pairs if p != NEW]
print(f"{len(pairs)} combinations, {len(seen)} in training. A caption is {read(*NEW).tolist()}")
```
```text
12 combinations, 11 in training. A caption is [0, 4, 7]
```

### Step 3: training

`eye` is a small CNN, `reader` turns three words into a vector. At each step we give four different photos for each caption.

There is an important detail. If we put the same sentence twice in the group, the second would count as a **wrong** answer for the photo of the first. So each caption appears just once and `owner` remembers which one each photo belongs to.

```python
def layer(a, b): return nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.GroupNorm(8, b), nn.ReLU())

eye = nn.Sequential(layer(3, 32), layer(32, 64), layer(64, 64), nn.Flatten(), nn.Linear(576, 32))
reader = nn.Sequential(nn.Embedding(len(WORDS), 32), nn.Flatten(), nn.Linear(96, 32))
log_heat = nn.Parameter(torch.tensor(2.0))                       # learned as well
opt = torch.optim.AdamW([*eye.parameters(), *reader.parameters(), log_heat], lr=2e-3)

captions = torch.stack([read(*p) for p in seen])
owner = torch.arange(len(seen)).repeat_interleave(4)             # 4 photos for each caption
plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=1201)
for step in range(1201):
    x = torch.stack([draw(*seen[k]) for k in owner.tolist()])
    table = unit(eye(x)) @ unit(reader(captions)).T * log_heat.exp()
    photo_to_text = F.cross_entropy(table, owner)
    text_to_photo = -table.log_softmax(0)[torch.arange(len(x)), owner].mean()
    loss = (photo_to_text + text_to_photo) / 2
    opt.zero_grad(); loss.backward(); opt.step(); plan.step()
    if step % 400 == 0: print(f"step {step}: loss {loss.item():.3f}, heat {log_heat.exp():.1f}")
```
```text
step 0: loss 3.387, heat 7.4
step 400: loss 1.331, heat 8.7
step 800: loss 0.778, heat 10.6
step 1200: loss 0.729, heat 11.2
```

The loss cannot reach zero: each sentence has four right photos, and the reading by columns can give each at most 25%. The minimum here is about 0.69.

### Step 4: the decisive test

```python
@torch.no_grad()
def look(*what, n=60): return unit(eye(torch.stack([draw(*what) for _ in range(n)])))

with torch.no_grad(): classes = unit(reader(torch.stack([read(*p) for p in pairs])))

def accuracy(p): return ((look(*p) @ classes.T).argmax(1) == pairs.index(p)).float().mean().item()

print(f"combinations seen in training: {sum(map(accuracy, seen)) / len(seen):.0%}")
print(f"'a {' '.join(NEW)}', never seen: {accuracy(NEW):.0%} (at random {1 / len(pairs):.0%})")
```
```text
combinations seen in training: 99%
'a yellow cross', never seen: 77% (at random 8%)
```

![Learning colours and shapes separately allows new combinations](figures/combos.en.svg)

*To recognise it, it must have understood "yellow" and "cross" as two separate ideas.*

77%, against 8% for someone guessing at random, on something it has never seen. A normal classifier would score zero by definition, because that class would not exist.

### Step 5: searching with words

With the same vectors you get a search engine. The vectors of the photos are computed once, then each search is a single product between matrices.

```python
gallery = [pairs[k] for k in torch.randint(0, len(pairs), (200,)).tolist()]
with torch.no_grad(): album = unit(eye(torch.stack([draw(*p) for p in gallery])))

def search(*words, k=5):
    """The photos closest to a sentence"""
    with torch.no_grad(): score = album @ unit(reader(read(*words)[None]))[0]
    return [" ".join(gallery[i]) for i in score.topk(k).indices.tolist()]

print("search 'a blue circle':", search("blue", "circle"))
```
```text
search 'a blue circle': ['blue circle', 'blue circle', 'blue circle', 'blue circle', 'blue circle']
```

### Step 6: "none of these"

Now a shop knows only the red and green objects, but blue and yellow ones also pass through the photos. The model picks the nearest class anyway. Let us look at how near it really was.

```python
some = [p for p in pairs if p[0] in ("red", "green")]            # the classes the shop knows
vectors = classes[[pairs.index(p) for p in some]]
inside = torch.cat([(look(*p) @ vectors.T).amax(1) for p in some])
outside = torch.cat([(look(*p) @ vectors.T).amax(1) for p in pairs if p not in some])
print(f"best similarity: known things {inside.mean():.2f}, unknown things {outside.mean():.2f}")
for limit in (-1, 0.5, 0.8):
    print(f"threshold {limit:>4}: known kept {(inside > limit).float().mean():.0%},",
          f"unknown refused {(outside <= limit).float().mean():.0%}")
```
```text
best similarity: known things 0.96, unknown things 0.38
threshold   -1: known kept 100%, unknown refused 0%
threshold  0.5: known kept 100%, unknown refused 82%
threshold  0.8: known kept 100%, unknown refused 97%
```

![Unknown things have a lower similarity: a threshold can refuse them](figures/refuse.en.svg)

*This is how thresholds are chosen: by looking at the two groups on your own data.*

Without a threshold it accepts everything. With 0.8 it refuses 97% of the unknown things and loses almost nothing. In real models the two groups overlap more and the values are different: the threshold must be measured, never copied.

Run it: `python learn.py run 37`.

## In production

### Using a real model

```python
from transformers import pipeline

look = pipeline("zero-shot-image-classification", model="google/siglip2-base-patch16-224")
print(look("shelf.jpg", candidate_labels=["an empty shelf", "a full shelf", "a messy shelf"]))
```

**SigLIP 2** is a good starting point. Compared with CLIP it uses a different loss, which judges each pair on its own instead of making them compete, and it understands many languages. **OpenCLIP** collects dozens of open models with different licences.

### Writing good sentences

The text matters as much as the model.

- **Context:** "a photo of a crane" leaves the doubt between machine and bird. "A crane on a building site" does not.
- **Several sentences per class:** compute the vectors of "a photo of…", "a close-up of…", "a blurry photo of…" and take the average. It costs nothing, because they are computed just once.
- **The style of captions:** the model has read descriptions from the web, not internal codes. "Defect type B4" tells it nothing.

### A search engine for your photos

It is the first project to do with these models, and the one that pays most.

1. **Just once:** compute the vector of each photo and save it with the name of the file. With a GPU you do hundreds of photos per second.
2. **At every search:** compute the vector of the sentence and take the nearest photos. Up to a few hundred thousand photos the matrix product of step 5 is enough. Beyond that you need a vector index, for example FAISS or pgvector.
3. **Normal filters:** date, place and folder are handled with a database, not with the model. "Photos from 2024 with a dog on the beach" means filtering by year and then searching for "a dog on the beach".

The same machine searches **starting from a photo**: you use its vector in place of the sentence's. It is useful for finding duplicates, and for the most common question when improving a model: "I have this mistake, are there other similar photos in my archive?".

### How much to trust it

A model that works without training invites you to skip the check. Do not. Label by hand 200 photos taken from your case, compute how many it gets right for each class and try three or four ways of writing the sentences. A couple of hours are enough, and often the difference between one sentence and another is 10 points. Choose the sentences on half of the photos and measure on the other half, otherwise you are choosing the lucky ones.

### From words to boxes

The same idea works for finding objects. **Grounding DINO** and **OWLv2** receive a photo and a sentence, and return the boxes. **SAM 3** also gives the masks.

```python
find = pipeline("zero-shot-object-detection", model="IDEA-Research/grounding-dino-tiny")
print(find("site.jpg", candidate_labels=["a yellow helmet.", "a ladder."], threshold=0.35))
```

They are heavy models, hard to run on a camera. The cleverest way of using them is another:

![The large model prepares the data for the small one](figures/workflow.en.svg)

*In a few days you get a fast detector for a class that did not exist in any dataset.*

### If you have some labels

With 10-20 photos per class try a linear classifier on the image vectors, as in transfer learning. It usually beats the sentences. A good habit is to start from the sentences to have a result at once, and move to the classifier when the first corrections arrive.

### Where it fails

- **Counting:** "three apples" and "five apples" have almost equal vectors.
- **Relations:** it confuses "the dog chases the cat" with "the cat chases the dog".
- **Fine details:** different models of the same car, tiny defects.
- **Negations:** "a room without chairs" gets close to photos with chairs.

## Where it breaks

- **Similarities read as probabilities.** 0.27 can be a very high value. Compare the sentences with each other and measure thresholds on your data.
- **No way out.** Without a threshold or an "other" class, a tractor will always become a dog or a cat.
- **Text inside the photo.** The model can read: an apple with an "iPod" note stuck on it can become an iPod. Take care if someone can write on it on purpose.
- **Prejudices from the web.** About people, jobs and nationalities it has learned stereotypes. Do not use it for decisions that concern them.
- **Vectors from different models.** They cannot be compared. If you change model, the whole archive must be recomputed.
- **Forgetting to normalise.** Without length 1 the dot product rewards long vectors, not similar ones.

## Key terms

| Term | What it means |
|---|---|
| CLIP | A model that puts photos and sentences in the same space |
| Encoder | The network that turns a photo or a sentence into a vector |
| Shared space | The space in which vectors of photos and text can be compared |
| Contrastive learning | Learning by bringing right pairs together and pushing the others apart |
| Temperature | Controls how strict the comparison is |
| Zero-shot | Recognising a class without having seen examples of it |
| Open-vocabulary | Accepting classes described in words |
| Prompt | The sentence that describes the class |
| Grounding DINO | A detector that looks for objects from a sentence |

## Exercise: A classifier made of words that can say "none of these"

A classifier based on CLIP always picks one of your classes, even in front of a photo of something else entirely. Build one that can refuse, and measure the search for photos from a sentence. The `unit` function, which brings a vector to length 1, is ready.

- **`class_vectors`** creates one vector per class by averaging several sentences ("a photo of…", "a close-up of…"). *Hint: `template.format(name)` inserts the name. Normalise each vector, average, then normalise again.*
- **`classify`** returns the name of the nearest class, or `None` if the similarity is too low. *Hint: a matrix product gives all the similarities at once.*
- **`choose_minimum`** finds the best threshold from two groups of examples: photos that belong to a class and photos that have nothing to do with them. *Hint: try each value of the first group as a threshold and count the right decisions.*
- **`recall_at_k`** says how many sentences find their photo among the first `k`. *Hint: for each sentence count how many photos have a higher similarity than the right one. They must be fewer than `k`.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 37
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** The vectors (0.6, 0.8) and (0.8, 0.6) have length 1. What is their similarity? *Hint: multiply the numbers in pairs and add up.*
2. **Removing a whole colour.** Leave all three yellow shapes out of training. Does it still recognise the yellow cross? Why? *Hint: what can it know about the word "yellow"?*
3. **Two new combinations.** Remove two, for example yellow cross and blue square, and measure both. *Hint: turn `NEW` into a list.*
4. **The right threshold.** In step 6 find the threshold that maximises the sum of known accepted and unknown refused. *Hint: try twenty of them with a loop.*

**Done when** you have built a search engine for your photos and, on 20 searches written **before** seeing the results, the right photo is among the first five at least 15 times. Also note which kinds of request fail.

## Check your understanding

**1. What does CLIP learn during training?**

- **A.** To write captions
- **B.** To give nearby vectors to a photo and its caption, and distant ones to wrong pairs
- **C.** To recognise 1,000 fixed classes

<details>
<summary>Answer</summary>

**B.** Photos and text end up in the same space, so they can be compared directly.

</details>

**2. You want to add the class "scooter" to a classifier based on CLIP. What do you do?**

- **A.** Collect a thousand photos and retrain
- **B.** Write the sentence, compute its vector and add it to the list
- **C.** Change the image encoder

<details>
<summary>Answer</summary>

**B.** The classes are sentences. No training: it is the main advantage of the approach.

</details>

**3. Your classes are "dog" and "cat", and a photo of a tractor arrives. What does the model answer?**

- **A.** It gives an error
- **B.** "Tractor"
- **C.** One of the two, because it always picks the most similar

<details>
<summary>Answer</summary>

**C.** You need a threshold on similarity, below which the answer is "none of these".

</details>

**4. The similarity between a photo and "a dog" is 0.27. Does it mean there is a 27% probability that it is a dog?**

- **A.** No, it is a value to compare with those of the other sentences
- **B.** Yes
- **C.** Yes, but only with sharp photos

<details>
<summary>Answer</summary>

**A.** In CLIP 0.27 can be a high similarity. What counts is the comparison, and for a threshold you must measure on your own data.

</details>

**5. You have 20 labelled photos per class. What is worth trying?**

- **A.** A linear classifier on the image vectors
- **B.** A CLIP trained from scratch
- **C.** Only the comparison with the sentences

<details>
<summary>Answer</summary>

**A.** When you have even a few labels, a linear classifier on the same features usually beats the sentences.

</details>

## Go deeper

- [Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020)
- [SigLIP 2](https://arxiv.org/abs/2502.14786)
- [Grounding DINO](https://arxiv.org/abs/2303.05499)

---

[← 36. Vision Transformer: reading a photo like a sentence](../36-vision-transformer/README.md) &nbsp;·&nbsp; [38. Learning from photos without labels →](../38-self-supervised-vision/README.md)
