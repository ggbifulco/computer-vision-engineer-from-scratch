[Computer Vision Engineer from scratch](../../../README.md) / [Modern vision](../README.md)

# Vision-language models in practice

How an LLM learns to see, when to use it and when not.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/23-vision-language-models/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-language-models)

## Why you need it

"Is the fire extinguisher reachable or is something in front of it?" Until recently this took a dataset and weeks of work. Today a vision-language model (VLM) answers at once. The craft becomes knowing when to trust it, how to check it, and when to replace it with something a thousand times cheaper.

## How it works

The commonest recipe has three parts: a **vision encoder** (often a SigLIP-like ViT), a **projector** translating its vectors into the LLM's width, and the **LLM**, which reads them as if they were words. You train the projector first, then the whole on instruction examples with images.

Practical consequences:
- **Resolution costs tokens.** An image can be worth from a few hundred to many thousands, and if shrunk too far small text vanishes.
- **Weak spots**: counting, measuring, left and right, tiny differences between two images.
- **Visual hallucination**: it describes plausible objects that are not there. A laid table "must" have a fork.

## Build it

An evaluation that measures exactly hallucination: paired questions, one on a present object and one on a plausible but absent one. Both models are simulated.

```python
import math, random
random.seed(0)

COMPANIONS = {"plate": "fork", "keyboard": "mouse", "bed": "pillow", "car": "traffic light"}
scenes = []
for _ in range(400):
    main = random.choice(list(COMPANIONS)); objs = {main}
    if random.random() < 0.5: objs.add(COMPANIONS[main])                   # half the time the usual companion is there
    scenes.append(objs)

def probes(objs):
    """Balanced yes/no questions: one present object, one absent but tempting or random."""
    main = next(o for o in objs if o in COMPANIONS)
    yield main, True, "present"
    c = COMPANIONS[main]
    yield c, c in objs, "companion present" if c in objs else "companion absent"
    other = random.choice([o for o in COMPANIONS if o not in objs]); yield other, False, "unrelated absent"

def language_prior_model(objs, q):                                         # answers what is plausible, barely looks
    main = next(o for o in objs if o in COMPANIONS); return q in objs or q == COMPANIONS[main]
def looking_model(objs, q): return (q in objs) if random.random() < 0.93 else (q not in objs)

for name, model in {"plausible": language_prior_model, "looking": looking_model}.items():
    by = {}
    for s in scenes:
        for q, truth, kind in probes(s): by.setdefault(kind, []).append(model(s, q) == truth)
    total = [x for v in by.values() for x in v]
    print(f"{name:10s} overall {sum(total) / len(total):.0%} | " + ", ".join(f"{k} {sum(v) / len(v):.0%}" for k, v in sorted(by.items())))

def visual_tokens(w, h, patch=14, merge=2, max_tokens=None):               # a common scheme, check your model's docs
    cells = math.ceil(w / (patch * merge)) * math.ceil(h / (patch * merge))
    return min(cells, max_tokens) if max_tokens else cells
for w, h in [(448, 448), (1280, 960), (2480, 3508)]: print(f"{w}x{h}: about {visual_tokens(w, h)} visual tokens")

def monthly(images, per_image): return images * per_image
print("1M images a month: VLM at 0.002 each = %d, own detector at 0.00002 = %d" % (monthly(1e6, .002), monthly(1e6, .00002)))
```

The first model looks passable overall. Only the "companion absent" category reveals that it is not looking.

Run it: `python learn.py run 23`. On a laptop CPU it prints (times will differ):

```text
plausible  overall 84% | companion absent 0%, companion present 100%, present 100%, unrelated absent 100%
looking    overall 93% | companion absent 95%, companion present 93%, present 93%, unrelated absent 92%
448x448: about 256 visual tokens
1280x960: about 1610 visual tokens
2480x3508: about 11214 visual tokens
1M images a month: VLM at 0.002 each = 2000, own detector at 0.00002 = 20
```

## In production

Use VLMs for complex documents, open questions, rare cases, prototypes and **pre-annotation**. Ask for structured answers with a "not visible" field. Crop the interesting area before sending: it improves accuracy and cuts cost. A mature product typically goes: VLM to start, collect and review answers, a specialised model for frequent cases, the VLM as fallback for the rest.

## Where it breaks

- **Instructions inside images.** A sign or screenshot can contain hostile text: everything about prompt injection applies.
- **Eyeballed coordinates.** Many models give rough boxes. Pair with a detector when precision matters.
- **Leading questions.** "Where is the dog?" assumes there is one. Ask first whether there is.

## Exercise: Read the boxes, catch the hallucinations

A VLM answers in text, so its boxes must be parsed and checked like any untrusted input. Then measure hallucination with **paired** questions: only a model that gets both the present and the absent object right is really looking.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 23
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Choose a real visual check (shelves, building site, documents), write 40 paired present/absent questions and evaluate a VLM. **Done when** you know the hallucination rate and decide which cases need human review.

## Check your understanding

**1. How does an image get into an LLM?**

- **A.** As a JPEG file
- **B.** As a caption written by another model
- **C.** As a sequence of visual tokens projected into its space

<details>
<summary>Answer</summary>

**C.** A vision encoder makes vectors and a projector fits them to the LLM's width.

</details>

**2. Counting bolts on a belt at 60 frames per second. Use a VLM?**

- **A.** No: a small detector is faster, cheaper and more accurate
- **B.** Yes, it understands everything
- **C.** Yes, but at high temperature

<details>
<summary>Answer</summary>

**A.** The VLM can, however, pre-annotate the data you train the detector on.

</details>

## Go deeper

- [Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485)
- [Eyes Wide Shut? Exploring the Visual Shortcomings of Multimodal LLMs](https://arxiv.org/abs/2401.06209)
- [ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449)

---

[← 22. Diffusion: generating by removing noise](../22-diffusion/README.md) &nbsp;·&nbsp; [24. Quantization: the same weights in fewer bits →](../../06-in-the-field/24-quantization/README.md)
