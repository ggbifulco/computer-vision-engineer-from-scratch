"""Docker and CI/CD: releasing without breaking things

An AI app changes every week: code, prompt, model. You learn to package it so that it works everywhere and to build a pipeline that stops worse versions by itself.
https://futureintelligence.space/academy/paths/computer-vision-engineer/docker-cicd
"""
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
