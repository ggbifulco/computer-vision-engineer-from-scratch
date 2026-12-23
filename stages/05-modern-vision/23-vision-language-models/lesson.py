"""Vision-language models in practice

How an LLM learns to see, when to use it and when not.
https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-language-models
"""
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
