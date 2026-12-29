[Computer Vision Engineer from scratch](../../../README.md) / [MLOps: making the system last](../README.md)

# Docker and CI/CD: releasing without breaking things

An AI app changes every week: code, prompt, model. You learn to package it so that it works everywhere and to build a pipeline that stops worse versions by itself.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 130 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/44-docker-cicd/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/docker-cicd)

## Why you need it

"It works on my PC." It is the most famous sentence of those who write software, and it is usually true. The problem is that the server is not your PC: it has another version of Python, a newer library, a missing file.

With AI apps a second sentence is added: **"I only changed one word in the prompt"**. The code is identical, the tests are green, and yet since yesterday the assistant has been promising refunds that do not exist.

Imagine a bakery that ships cakes. It needs two things:

- a **box** that protects the cake, the same for every courier;
- a **check** before shipping: weight, looks, a taste.

The box is **Docker**: it puts the program and everything it needs into a single package. The check is **CI/CD**, an automatic chain that tries the app at every change and publishes it only if it passes.

In this lesson you learn to:

- build an image in one second instead of ninety, and without leaving keys inside;
- test an AI app without paying for the model at every test;
- set up a quality check that tells a real worsening from a random swing;
- publish to a few users at a time, and go back in an instant.

It is enough to have already built an API for a model, in one of the previous lessons. The example is an assistant based on an LLM, the hardest case to check: its answers are tested with a list of questions and expected answers, called **evals**. If your model gives a number, or works on photos, the pieces are the same: near the end you will find what changes.

## How it works

### Image and container

An **image** is a package containing a small Linux system, Python, the libraries in their exact versions and your code. A **container** is an image being run. The relationship is that between a printed recipe and the cake in the oven: from a single image you can start ten identical containers.

![One image, the same everywhere](figures/container.en.svg)

*It is built once. What you tried is exactly what you publish.*

The last sentence of the caption is the point. If you rebuild the package on the server, you have tried one thing and you publish another.

The image is described in a file, the **Dockerfile**: a list of instructions, one per line. `FROM` chooses the base, `COPY` adds files, `RUN` runs a command, `CMD` says what to start.

### A pile of transparent sheets

Each instruction creates a **layer**. Think of transparent sheets placed one on top of the other: on each there is only what changed, and looking from above you see the result.

Docker keeps the sheets already made and reuses them, on two conditions: the instruction and its files are the same, and **none of the sheets below has changed**. If you redo one, you must redo those above it too. So the order matters a great deal.

![What is done again after changing the prompt](figures/cache.en.svg)

*On the left the prompt is copied before the libraries: changing it forces you to install everything again.*

The rule is simple: **what rarely changes first, what always changes last**.

Something else follows from the transparent sheets, less pleasant. If you write a password on one sheet and stick a white square over it on the next, it cannot be seen from above any more. But you only have to pull out the sheet.

### A chain of checks

**CI** stands for *continuous integration*: at every change a clean machine downloads the code, builds the image and starts the checks. **CD**, *continuous delivery*, is the next step: if everything is green, the new version goes online, by itself or with one click.

![Cheap checks first, expensive ones later](figures/pipeline.en.svg)

*Times and costs are those of the example you will write. The order is no accident.*

A typo is discovered in a minute without spending anything. It would be absurd to notice it after paying for 200 calls to the model.

### Ordinary tests and AI tests

With the same input a traditional program always gives the same output, and a test can demand the exact result. A model does not. The solution is to split:

| | Tests | Evals |
|---|---|---|
| Question | is **my code** right? | does the **system** answer well? |
| Model | recorded answers, always the same | the real one |
| Outcome | passes or does not | a percentage, with an uncertainty |
| Cost | nothing, a few seconds | a few euros, minutes |
| When | at every change | when prompt, model, data or search change |

Recorded answers work like this: the first time you really call the model and save the answer to a file. From then on the tests reread the file.

### When is a drop really a drop?

Suppose your system is right 90% of the time. You measure it on 200 cases. Will you get 90%? Hardly ever: sometimes 88, sometimes 92, just through the luck of which answers come out. The typical swing is the **standard error**, already met in the statistics lesson:

$$
\text{SE} = \sqrt{\frac{p\,(1 - p)}{n}}
$$

$p$ is the real quality, $n$ the number of cases. With $p = 0.9$ and $n = 200$ it is $\sqrt{0.09 / 200} \approx 0.021$, that is, 2.1 points. 95% of the time the measure falls within two standard errors: between 86% and 94%.

![Few cases, uncertain measure](figures/noise.en.svg)

*To halve the uncertainty you need four times the cases, because $n$ is under the root.*

The consequence surprises many: a check saying "the new version must do at least as well as the old one" rejects **about half** of the identical versions. After a week of false alarms the team learns to ignore it, and that day it stops being useful.

There are three remedies, best used together:

- a **margin**: you block only if the drop exceeds what chance can do;
- the **paired** comparison: same questions for the two versions, looking only at those whose outcome changes;
- a few **critical cases** that must never go wrong: one broken is enough to stop everything.

### A few users at a time

Evals contain the questions that came to your mind. Users will ask others. That is why the last check is reality, taken in small doses. It is called a **canary release**, after the canaries miners took into the tunnels to notice gas.

![A few users at a time](figures/gradual.en.svg)

*If something goes wrong, 5% of the users notice. And not for long.*

For this to work, going back (**rollback**) must be immediate. With images it is: the previous version already exists, ready, you only have to restart it.

## Build it

Docker does not run inside a notebook, so we write a miniature one: you will understand its rules better than by reading them. Then we move on to the pipeline.

### Step 1: why "it works on my PC"

`RELEASED` says on which day each version came out. We install the same libraries on day 5 on the PC and on day 30 on the server.

```python
RELEASED = {"fastapi": [("0.110", 1), ("0.168", 20)],     # version and day of release
            "numpy": [("1.26", 1), ("2.4", 12)]}

def install(requirements, day):
    """What you really get, installing on a certain day."""
    out = {}
    for line in requirements:
        name, _, pinned = line.partition("==")
        out[name] = pinned or [v for v, released in RELEASED[name] if released <= day][-1]
    return out

for requirements in (["fastapi", "numpy"], ["fastapi==0.110", "numpy==1.26"]):
    mine, server = install(requirements, day=5), install(requirements, day=30)
    print(requirements)
    print("   my PC :", mine, "\n   server:", server, "\n   same?  ", mine == server)
```
```text
['fastapi', 'numpy']
   my PC : {'fastapi': '0.110', 'numpy': '1.26'}
   server: {'fastapi': '0.168', 'numpy': '2.4'}
   same?   False
['fastapi==0.110', 'numpy==1.26']
   my PC : {'fastapi': '0.110', 'numpy': '1.26'}
   server: {'fastapi': '0.110', 'numpy': '1.26'}
   same?   True
```

The requirements file was identical, the result was not. Writing the exact versions, with `==`, solves it. In practice a tool does it for you, producing a **lock file** with all the versions, including those of the libraries used by your libraries.

### Step 2: layers and cache

`build` walks through the recipe. The name of each layer is a fingerprint of three things: the previous layer, the instruction, the content of the files. If the name already exists, the layer is reused. The seconds are made up but plausible.

```python
import hashlib
short = lambda *parts: hashlib.sha256(repr(parts).encode()).hexdigest()[:8]

def build(recipe, files, cache):
    """A layer is reused if its line, its files and everything before it are the same."""
    parent, seconds = "", 0
    for line, needs, cost in recipe:
        name = short(parent, line, {f: files[f] for f in needs})
        if name not in cache: cache[name] = line; seconds += cost
        parent = name
    return parent, seconds

everything = ["requirements.txt", "app.py", "prompt.txt"]
careless = [("FROM python", [], 20), ("COPY . .", everything, 1), ("RUN pip install", [], 90)]
careful = [("FROM python", [], 20), ("COPY requirements.txt .", ["requirements.txt"], 1),
           ("RUN pip install", [], 90), ("COPY . .", everything, 1)]
for name, recipe in (("careless", careless), ("careful", careful)):
    files, cache = {"requirements.txt": "fastapi==0.110", "app.py": "v1", "prompt.txt": "v1"}, {}
    _, first = build(recipe, files, cache)
    files["prompt.txt"] = "v2"                            # one word changed in the prompt
    _, second = build(recipe, files, cache)
    print(f"{name:9s} first build {first:3d} s, after changing the prompt {second:3d} s")
```
```text
careless  first build 111 s, after changing the prompt  91 s
careful   first build 112 s, after changing the prompt   1 s
```

From 91 seconds to 1, by moving one line. With twenty changes a day it is half an hour of waiting saved, and whoever does not wait tries more often.

### Step 3: the secret left on the sheet

Three layers: the code, a key copied by mistake, its deletion.

```python
layers = [{"app.py": "print('hi')"},
          {".env": "KEY=sk-live-83f"},                    # copied by mistake
          {".env": None}]                                 # deleted

def visible(layers):
    """What you see inside the container: the last layer wins."""
    out = {}
    for layer in layers: out |= layer
    return {name: text for name, text in out.items() if text is not None}

print("inside the container:", list(visible(layers)))
print("inside the image    :", [layer[".env"] for layer in layers if layer.get(".env")])
```
```text
inside the container: ['app.py']
inside the image    : ['KEY=sk-live-83f']
```

From the inside the file does not exist. In the image it is still there, and anyone who downloads it can read it. If it happens, deleting is not enough: the key must be **revoked** and replaced. To prevent it you use a `.dockerignore` file, listing what must never get in.

### Step 4: testing without paying

`Recorder` takes the model's place. The code under test, `total`, must turn "€ 39,50" into the number 39.5: that is what we want to test, not how good the model is.

```python
import json, tempfile
from pathlib import Path

class Recorder:
    """The first time calls the model and writes the answer down; then it rereads it."""
    def __init__(self, folder, model=None):
        self.folder, self.model, self.calls = Path(folder), model, 0
    def __call__(self, prompt):
        file = self.folder / f"{short(prompt)}.json"
        if file.exists(): return json.loads(file.read_text())["answer"]
        if self.model is None: raise LookupError("prompt changed: record the answer again")
        self.calls += 1
        answer = self.model(prompt)
        file.write_text(json.dumps({"prompt": prompt, "answer": answer}))
        return answer

def total(invoice, llm):
    """The code under test: asks the model for the amount and turns it into a number."""
    reply = llm(f"Total of this invoice, digits only: {invoice}")
    return float(reply.replace("€", "").replace(",", "."))

folder = tempfile.mkdtemp()
real = Recorder(folder, model=lambda prompt: "€ 39,50")
print("recording:", total("2 chairs 39,50", real), "| paid calls:", real.calls)
test = Recorder(folder)                                   # in the tests: no model, no key
print("test     :", total("2 chairs 39,50", test), "| paid calls:", test.calls)
try: total("3 chairs 60,00", test)
except LookupError as error: print("new prompt:", error)
```
```text
recording: 39.5 | paid calls: 1
test     : 39.5 | paid calls: 0
new prompt: prompt changed: record the answer again
```

The last line is a deliberate choice. If the prompt changes, the old answer is no longer valid, and the test **fails** instead of using stale data.

### Step 5: a gate that does not cry wolf

`blocked` repeats the comparison 3,000 times and counts how often the new version is stopped. The old one is at 90%.

```python
import random
from math import comb, sqrt

def spread(p, n): return sqrt(p * (1 - p) / n)

print("a system that is right 90% of the time, measured on")
for n in (20, 50, 200, 1000):
    low, high = .9 - 2 * spread(.9, n), min(1, .9 + 2 * spread(.9, n))
    print(f"  {n:4d} cases: usually between {low:.0%} and {high:.0%}")

def blocked(gate, p_new, n=200, runs=3000, seed=0):
    """How often a gate stops a version whose real quality is p_new. The old one is at 90%."""
    rng, stopped = random.Random(seed), 0
    for _ in range(runs):
        old, new = (sum(rng.random() < p for _ in range(n)) for p in (.9, p_new))
        stopped += not gate(old / n, new / n, n)
    return stopped / runs

strict = lambda old, new, n: new >= old
tolerant = lambda old, new, n: new >= old - 1.64 * sqrt(2) * spread(.9, n)
print("version        equal   5 points worse   10 points worse")
for name, gate in (("new >= old", strict), ("with a margin", tolerant)):
    same, worse, bad = (blocked(gate, p) for p in (.9, .85, .8))
    print(f"{name:14s} {same:5.0%} {worse:16.0%} {bad:17.0%}")
```
```text
a system that is right 90% of the time, measured on
    20 cases: usually between 77% and 100%
    50 cases: usually between 82% and 98%
   200 cases: usually between 86% and 94%
  1000 cases: usually between 88% and 92%
version        equal   5 points worse   10 points worse
new >= old       47%              93%              100%
with a margin     6%              53%               93%
```

Read the table by columns. First: an **identical** version. The strict gate stops it 47% of the time, the one with a margin 6%. Second: a real worsening of 5 points. With the margin almost half get away. It is the price to pay: 200 cases are not enough to see small differences with confidence.

### Step 6: comparing case by case

You can do better without adding cases. If the two versions answer the **same** questions, those with the same outcome say nothing: only the lost and the gained ones count. The probability is computed with the **sign test**: if the two versions were worth the same, lost and gained would be like heads and tails.

```python
def paired(old, new, critical):
    """Same cases, two versions. Blocks if a critical case breaks or losses clearly beat gains."""
    lost = [c for c in old if old[c] and not new[c]]
    gained = [c for c in old if new[c] and not old[c]]
    n = len(lost) + len(gained)
    chance = sum(comb(n, k) for k in range(len(lost), n + 1)) / 2 ** n if n else 1
    broken = [c for c in lost if c in critical]
    if broken: return False, f"critical case broken: {broken[0]}"
    if chance < 0.05: return False, f"{len(lost)} lost, {len(gained)} gained: it is not chance"
    return True, f"{len(lost)} lost, {len(gained)} gained"

old = {f"case {i}": i % 10 != 0 for i in range(200)}      # 90% right
def change(lost, gained):
    new = dict(old)
    for c in [c for c in old if old[c]][:lost]: new[c] = False
    for c in [c for c in old if not old[c]][:gained]: new[c] = True
    return new

for name, new, critical in (("better prompt", change(3, 9), {"case 150"}),
                            ("worse prompt", change(14, 3), set()),
                            ("one bad mistake", change(1, 9), {"case 1"})):
    print(f"{name:16s}", *paired(old, new, critical))
```
```text
better prompt    True 3 lost, 9 gained
worse prompt     False 14 lost, 3 gained: it is not chance
one bad mistake  False critical case broken: case 1
```

The third line shows critical cases at work. That version gains 9 and loses one, so on average it is better. But that one is "do not promise refunds", and the version is stopped.

### Step 7: the pipeline

Three different changes, the same chain. Look at where each one stops and how much it cost to find out.

```python
def pipeline(steps):
    """Cheap checks first. Stops at the first failure: later steps would be wasted money."""
    minutes = euros = 0
    for name, check, took, cost in steps:
        minutes += took; euros += cost
        ok = check()
        print(f"  {'pass' if ok else 'FAIL'}  {name:18s} {minutes:4.1f} min  {euros:4.2f} euro")
        if not ok: return "not published"
    return "published"

yes = lambda: True
gate = lambda new: (lambda: paired(old, new, set())[0])
for title, tests, new in (("a typo in the code", lambda: False, old),
                          ("a worse prompt", yes, change(14, 3)), ("all good", yes, change(3, 9))):
    print(title)
    steps = [("style and types", yes, .3, 0), ("tests, recorded", tests, .7, 0),
             ("build image", yes, 1.5, 0), ("evals, real model", gate(new), 6, 1.8),
             ("publish to 5%", yes, 1, 0)]
    print(" ", pipeline(steps))
```
```text
a typo in the code
  pass  style and types     0.3 min  0.00 euro
  FAIL  tests, recorded     1.0 min  0.00 euro
  not published
a worse prompt
  pass  style and types     0.3 min  0.00 euro
  pass  tests, recorded     1.0 min  0.00 euro
  pass  build image         2.5 min  0.00 euro
  FAIL  evals, real model   8.5 min  1.80 euro
  not published
all good
  pass  style and types     0.3 min  0.00 euro
  pass  tests, recorded     1.0 min  0.00 euro
  pass  build image         2.5 min  0.00 euro
  pass  evals, real model   8.5 min  1.80 euro
  pass  publish to 5%       9.5 min  1.80 euro
  published
```

The typo cost one minute and zero euros. The worse prompt passed all the tests, because the code was right: only the evals stopped it. Without them, it would have reached the users.

### Step 8: versions and gradual release

The name of the version includes everything that changes behaviour. `version` turns each user into a number from 0 to 99, always the same.

```python
def release(code, prompt, model, index): return short(code, prompt, model, index)

v1 = release("a91c", "prompt v12", "claude-opus-5-6", "docs-2026-12-01")
v2 = release("a91c", "prompt v13", "claude-opus-5-6", "docs-2026-12-01")
print("same code, other prompt:", v1, "->", v2)

def version(user, share):
    """The same user always gets the same number from 0 to 99."""
    return "new" if int(short("december", user), 16) % 100 < share else "old"

users = [f"user {i}" for i in range(10_000)]
at_5, at_25 = ({u for u in users if version(u, share) == "new"} for share in (5, 25))
print(f"new version: {len(at_5)} users, then {len(at_25)}; nobody goes back: {at_5 <= at_25}")

def watch(share, errors_new, errors_old, seen):
    """After `seen` answers: go up, or back to zero?"""
    limit = errors_old + 3 * sqrt(errors_old * (1 - errors_old) / seen)
    return 0 if errors_new > limit else min(100, share * 5)

for errors in (.05, .14):
    share = 5
    while 0 < share < 100: share = watch(share, errors, .05, seen=400)
    print(f"errors at {errors:.0%}: ends at {share}%")
```
```text
same code, other prompt: 9972ee6d -> af8e3208
new version: 512 users, then 2464; nobody goes back: True
errors at 5%: ends at 100%
errors at 14%: ends at 0%
```

Whoever received the new version at 5% keeps it at 25% too: it would be annoying if the assistant changed character at every visit. And the version that gets 14% wrong goes back to zero by itself, without waking anybody up.

Run it: `python learn.py run 44`.

## In production

### The API's Dockerfile

The one for a FastAPI service, like the API you have already built. `uv` is a tool that installs libraries respecting the lock file.

```dockerfile
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/
WORKDIR /app
ENV UV_NO_DEV=1

# 1. libraries: change rarely
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project

# 2. code and prompts: change every day
COPY app ./app

# 3. an ordinary user, not the administrator
RUN useradd --create-home runner
USER runner
EXPOSE 8000
CMD ["/app/.venv/bin/fastapi", "run", "app/main.py", "--port", "8000"]
```

`docker build -t shop-api .` builds it, `docker run -p 8000:8000 --env-file .env shop-api` starts it. The keys come in only **at start-up**, from outside: they are not in the image. In the `.dockerignore` file put at least `.env`, `.git`, `.venv` and the data.

A container remembers nothing: when it restarts, what it wrote on its own disk is lost. Uploaded files, conversations and counters go in a database or in external storage.

### The pipeline on GitHub Actions

One file in the `.github/workflows` folder and GitHub runs these steps at every proposed change.

```yaml
name: check
on: pull_request
permissions:
  contents: read

jobs:
  tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v6
      - uses: actions/setup-python@v5
        with: { python-version: "3.13" }
      - run: pip install uv && uv sync --locked
      - run: uv run ruff check .
      - run: uv run pytest            # recorded answers: no key needed
      - run: docker build -t shop-api .

  evals:
    needs: tests                      # only if the cheap checks passed
    if: github.event.pull_request.head.repo.full_name == github.repository
    runs-on: ubuntu-latest
    timeout-minutes: 20
    steps:
      - uses: actions/checkout@v6
      - uses: actions/setup-python@v5
        with: { python-version: "3.13" }
      - run: pip install uv && uv sync --locked
      - run: uv run python evals/gate.py --baseline evals/main.json --max-cost 5
        env:
          ANTHROPIC_API_KEY: ${{ secrets.EVAL_API_KEY }}
```

Three details that avoid trouble:

- **`needs: tests`** puts the evals after the free checks.
- **The `if` line** skips them for changes proposed by strangers. Whoever proposes code could write some that prints the key.
- **`--max-cost`** is a cap written in your own program: a wrong loop must not empty the account.

Use a separate key for the evals, with a spending limit. To publish to the cloud, instead of saving a password in GitHub, you can use **OIDC**: for each run the cloud issues a temporary permit, which expires by itself.

### When to run the evals

| What changes | Tests | Evals |
|---|---|---|
| text of a button, graphics | yes | no |
| code of the search or of the tools | yes | yes |
| prompt | yes | yes, all |
| version of the model | yes | yes, all, plus some reading by hand |
| new documents in the index | no | yes, those on search |

And once a day run them anyway, even without changes: models offered by others can change without you touching anything.

### Prompts are code

Keep prompts in files inside the repository, not on a page where anyone changes them on the fly. That way every change has an author, a reason, a passed check and a way back. If whoever writes them does not program, give them a comfortable page, but one that produces a proposed change like all the others.

### And with a classic model?

Take a model that predicts which customers will leave. The pipeline stays the same, with three differences:

- instead of the evals there is a fixed **control dataset**. You compute the chosen metric, for example AUC, and compare it with that of the model in use;
- the check takes a few seconds and no paid calls, so it can run at every change;
- the model file does **not** go into the repository, because it is heavy and changes often. It lives in a store, and in the image or the configuration you write only which version to load.

The sign test works here too: on the same cases, count those only the new model gets right and those only the old one does.

### And with a model for images?

Everything you have just read holds, plus three precautions:

- use `opencv-python-headless`: the normal version of OpenCV looks for graphics libraries that a container does not have, and stops at start-up;
- with a GPU start from an image that already contains CUDA, in the version PyTorch needs. It weighs several gigabytes, so install the libraries before copying the code, so as not to download them again at every change;
- among the tests put ten photos with their expected answer, including a rotated one, a black and white one and a damaged one. In a second they find preparation mistakes, which give no message at all.

## Where it breaks

- **Using `latest` as a version.** Yesterday it was one thing, today another. For the base, the libraries and the model always write a precise number.
- **Publishing an image different from the one tried.** You build once and the same one passes from one environment to the next.
- **Keys in the image or in the code.** Deleting them afterwards is useless. They must be revoked.
- **Tests that call the real model.** They are slow, they cost money, and they fail at random. After a while the team reruns them until they turn green.
- **A gate that is too strict.** It blocks half of the good versions, and soon someone switches it off.
- **Updating the expected answers to make the tests pass.** Before doing it, read what has changed: sometimes the test was right.
- **A rollback never tried.** It works on paper. Try it on a Tuesday morning, not during a failure.
- **The database changed together with the code.** If the new version removes a column, the old one can no longer restart. First you add, then you move, and only at the end you remove.

## Key terms

| Term | Meaning |
|---|---|
| **Image** | The package with the program and everything it needs. |
| **Container** | An image being run. |
| **Dockerfile** | The recipe for building the image. |
| **Layer** | The result of one instruction. Reused if nothing below has changed. |
| **Lock file** | The list of the exact versions of all the libraries. |
| **CI** | Building and testing automatically at every change. |
| **CD** | Publishing automatically what passed the checks. |
| **Gate** | A check that can stop the release. |
| **Canary release** | Giving a new version to a few users first. |
| **Rollback** | Going back to the previous version. |

## Exercise: Cache, secrets and a gate before release

Four functions behind Docker and a release pipeline.

- **`build`** computes how long a build takes with the cache. *Hint: a layer's fingerprint must include that of the previous layer too. That is why a change at the top redoes everything below.*
- **`leaked`** finds the secrets that can still be recovered. Deleting a file in a later layer does not remove it from the one it was copied into.
- **`gate`** decides whether a version can go out. A broken critical case always blocks it, a small drop does not. Missing cases count as wrong.
- **`gets_new_version`** chooses who tries the new version. *Hint: derive a fixed number between 0 and 99 from the name, instead of drawing lots each time.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 44
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Warm-up.** Your system is right 80% of the time and you measure it on 100 cases. Between which values will the measure usually fall? And with 400 cases? *Hint: two standard errors up and down.*
2. **A line in the wrong place.** Add to the `careful` recipe an instruction that downloads an embedding model (60 seconds). Where should it go, so that changing the prompt still costs 1 second?
3. **Too many gates.** Ten independent checks each wrongly block 5% of the good versions. How many good versions are stopped by at least one? *Hint: first compute the probability that none of the ten is wrong.* What would you change?
4. **Your pipeline.** Package an API you have already written and put the two jobs of this page on GitHub. Then deliberately propose a change that makes the prompt, or the model, worse.

**Done when** the bad change is stopped by the evals, the good one goes online without you touching the server, and going back takes less than a minute.

## Check your understanding

**1. What does a Docker image contain?**

- **A.** A picture of the app's screen
- **B.** The code with everything it needs to run
- **C.** Only the list of libraries

<details>
<summary>Answer</summary>

**B.** System, Python, libraries, code: that is why it behaves the same everywhere.

</details>

**2. Why does a Dockerfile copy `requirements.txt` first and the rest only later?**

- **A.** Because it is a small file
- **B.** For security
- **C.** So that, if only the code changes, the libraries are not installed again

<details>
<summary>Answer</summary>

**C.** A layer is reused only if everything before it stayed the same.

</details>

**3. You copied a key into the image by mistake and deleted it with the next instruction. Is it safe?**

- **A.** No: it stays in the previous layer, and must be revoked
- **B.** Yes, the file is gone
- **C.** Yes, if the image is small

<details>
<summary>Answer</summary>

**A.** Each layer keeps what it added. Whoever has the image can read it.

</details>

**4. The eval goes from 90% to 89% on 200 cases. What do you conclude?**

- **A.** The version got worse
- **B.** By itself it says nothing: on 200 cases such a difference also happens by chance
- **C.** The eval is broken

<details>
<summary>Answer</summary>

**B.** With 200 cases the measure swings by about 4 points up and down.

</details>

**5. What identifies a version of an AI app?**

- **A.** The commit of the code
- **B.** The date
- **C.** Code, prompt, model and data together

<details>
<summary>Answer</summary>

**C.** By changing just the prompt, the behaviour is another one.

</details>

## Go deeper

- [Docker: Building best practices](https://docs.docker.com/build/building/best-practices/)
- [FastAPI in containers](https://fastapi.tiangolo.com/deployment/docker/)
- [uv: Using uv in Docker](https://docs.astral.sh/uv/guides/integration/docker/)
- [GitHub Actions: Building and testing Python](https://docs.github.com/en/actions/tutorials/build-and-test-code/python)
- [GitHub Actions: OpenID Connect](https://docs.github.com/en/actions/concepts/security/openid-connect)

---

[← 43. Experiments: tracking them and comparing them well](../43-experiment-tracking/README.md) &nbsp;·&nbsp; [45. CI/CD for machine learning: releasing without fear →](../45-ci-cd-ml/README.md)
