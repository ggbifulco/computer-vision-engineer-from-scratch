"""Leading a technical project: deciding, writing, helping others grow

The part of senior work that is not code. You estimate honestly, choose between building and buying with numbers, write a design doc, give useful code reviews and find where the team depends on a single person.
https://futureintelligence.space/academy/paths/computer-vision-engineer/technical-leadership
"""
import numpy as np

rng = np.random.default_rng(0)
# most likely days for each task, as written by the team on the plan
plan = {"collect the documents": 5, "search": 8, "answers with sources": 6, "evaluation": 6,
        "access rules": 5, "web page": 5, "release": 5}

def one_project(n=100_000):
    """Real days: each task is often close to the plan, sometimes much longer, rarely shorter"""
    alone = np.exp(rng.normal(0.10, 0.45, (n, len(plan))))       # one task's surprises
    shared = np.exp(rng.normal(0.05, 0.20, (n, 1)))              # and those that hit them all
    return (np.array(list(plan.values())) * alone * shared).sum(1)

days = one_project()
planned = sum(plan.values())
print(f"the plan says {planned} days. Finished by then: {np.mean(days <= planned):.0%} of times")
for q in (0.5, 0.8, 0.95): print(f"  {q:.0%} sure: {np.quantile(days, q):.0f} days")

criteria = {"quality": 5, "cost": 3, "time to first version": 4, "control of the data": 4}
options = {"API of a provider": (4, 3, 5, 2), "open model on our GPUs": (3, 3, 2, 5),
           "product ready to use": (3, 2, 5, 2)}

def score(weights, marks): return np.dot(weights, marks) / np.sum(weights)

w = np.array(list(criteria.values()), float)
for name, marks in options.items(): print(f"{name:24} {score(w, marks):.2f}")

def how_often(options, tries=20_000):
    """Wobble the weights and the marks a little: who wins, and how many times?"""
    marks = np.array(list(options.values()), float)
    W = w * rng.uniform(0.6, 1.4, (tries, len(w)))
    M = marks + rng.normal(0, 0.5, (tries, *marks.shape))
    totals = (M * W[:, None]).sum(2) / W.sum(1)[:, None]
    return dict(zip(options, np.bincount(totals.argmax(1), minlength=len(options)) / tries))

print("how often each one wins if we are a little wrong:")
for name, v in how_often(options).items(): print(f"  {name:24} {v:.0%}")
strict = {k: v for k, v in options.items() if v[3] >= 4}         # data must stay in the company
print("if the data cannot leave:", list(strict))

MONTHS = np.arange(1, 37)

def cost(kind, requests):
    """Total euros after each month. People cost 6,000 euros a month"""
    if kind == "buy": return 5_000 + np.cumsum(500 + 0.020 * requests)
    build = np.where(MONTHS <= 3, 2 * 6_000, 0.5 * 6_000)        # two people, then half of one
    return np.cumsum(build + 1_500 + 0.002 * requests)           # plus the GPUs

for name, start, growth in (("small", 5e4, 1), ("growing", 5e4, 1.08), ("large", 4e5, 1)):
    traffic = start * growth ** MONTHS
    buy, build = cost("buy", traffic), cost("build", traffic)
    even = np.flatnonzero(build < buy)
    when = f"from month {MONTHS[even[0]]}" if len(even) else "never"
    print(f"{name:8} buy {buy[-1]:,.0f}, build {build[-1]:,.0f}; building pays off {when}")

def value(tries=200_000, trial_right=0.85, trial_cost=10):
    """Two ways, and we do not know which is better. Costs in days of work"""
    a_better = rng.random(tries) < 0.6                           # our feeling: A, 60 to 40
    says_a = np.where(rng.random(tries) < trial_right, a_better, ~a_better)
    out = {}
    for name, redo in (("easy to undo", 8), ("hard to undo", 120)):
        now = redo * np.mean(~a_better)                          # we choose A at once
        after = trial_cost + redo * np.mean(says_a != a_better)  # we try for two weeks, then choose
        out[name] = now, after
    return out

for name, (now, after) in value().items():
    print(f"{name}: deciding now costs {now:.0f} days on average, trying first {after:.0f}")

def team(limit, people=4, weeks=52, seed=3):
    """2 new jobs a week, 9 days of work each. Changing job every day wastes a third of it"""
    g, jobs, waiting, done = np.random.default_rng(seed), [], [], []
    for day in range(weeks * 5):
        waiting += [[day, g.gamma(6, 1.5)] for _ in range(g.poisson(0.4))]
        while waiting and len(jobs) < limit: jobs.append(waiting.pop(0))
        for p in range(people):                                  # everyone turns between their jobs
            mine = jobs[p::people]
            if mine: mine[day % len(mine)][1] -= 1.0 if len(mine) == 1 else 0.67
        done += [day - j[0] + 1 for j in jobs if j[1] <= 0]
        jobs = [j for j in jobs if j[1] > 0]
    return done

for limit in (4, 8, 16):
    runs = [team(limit, seed=s) for s in range(20)]
    print(f"at most {limit:2} open: {np.mean([len(r) for r in runs]):.0f} finished in a year, "
          f"{np.mean([np.mean(r) for r in runs]):.0f} days from request to end")

history = {"search.py": "Ada Ada Ada Ada Bruno Ada Ada", "access.py": "Bruno Bruno Bruno",
           "evals.py": "Carla Ada Carla Bruno Carla", "api.py": "Ada Bruno Carla Ada Dario",
           "billing.py": "Elio Elio Elio Elio"}                  # who wrote each change
here = {"Ada", "Bruno", "Carla", "Dario"}                        # Elio has left

def knows(authors, share=0.2):
    """People who wrote at least a fifth of the changes and still work here"""
    names = authors.split()
    return sorted(p for p in set(names) & here if names.count(p) / len(names) >= share)

for file, authors in sorted(history.items(), key=lambda x: len(knows(x[1]))):
    print(f"{file:11} known by {len(knows(authors))}: {', '.join(knows(authors)) or 'nobody'}")
for person in sorted(here):
    alone = [f for f, a in history.items() if knows(a) == [person]]
    if alone: print(f"if {person} goes on holiday, nobody knows {', '.join(alone)}")
