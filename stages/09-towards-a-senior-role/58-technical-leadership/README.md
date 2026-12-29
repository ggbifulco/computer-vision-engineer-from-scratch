[Computer Vision Engineer from scratch](../../../README.md) / [Towards a senior role](../README.md)

# Leading a technical project: deciding, writing, helping others grow

The part of senior work that is not code. You estimate honestly, choose between building and buying with numbers, write a design doc, give useful code reviews and find where the team depends on a single person.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/58-technical-leadership/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/technical-leadership)

## Why you need it

Two interviews for the same senior job. The question is: *"Tell me about a difficult technical choice."*

The first person answers: "We used Kubernetes because it is the standard." The second: "There were three of us, with 50,000 requests a month. I compared two roads, wrote two pages, asked security what worried them. We bought the service, with a plan for leaving it. After a year traffic had grown eight times and we did the sums again."

Both can program. The second knows how to **decide together with others and explain why**, and that is what people look for in a senior role. In job ads you find it written as *technical leadership*, *mentoring*, *design review*, *stakeholders*.

It is not a talent you are born with. They are habits, and many can be supported with a little calculation. In this lesson you use small simulations to see why plans fail, when it pays to build, how much it costs to keep too many jobs open. Then you find the text templates to use on Monday morning.

## How it works

### What changes from one level to the next

| | At the beginning | With experience | Senior |
|---|---|---|---|
| Receives | A task | A problem | A confused situation |
| Delivers | Code that works | A complete solution | The right problem, solved by several people |
| When stuck | Asks for help | Finds a way | Had noticed earlier, and warned |
| Is measured on | What they do | What they deliver | What the others manage to do |

### Each decision deserves different care

Two questions are enough: *how much does it matter?* and *can I go back?*

![How much care a decision deserves](figures/doors.en.svg)

*The most common mistake is treating everything in the same way: weeks of meetings for a colour, five minutes for the data format.*

The name of a function changes in a minute. The format in which you save the data of a million customers will be with you for years. The first you just decide. The second deserves a document.

### The design doc

A **design doc** is a text of one or two pages written **before** the code. It does three things: it forces you to think, it brings out objections while fixing things is still cheap, and it leaves a trace of the reasons.

![The parts of a design doc](figures/document.en.svg)

*The most read part is the first. The one that will save you in a year is the fourth.*

If after the first page nobody has understood what the problem is, the rest is useless.

### Estimating is saying how unsure you are

"How long will it take?" has an honest answer only if it contains a range. Tasks have a peculiarity: they can go much worse than expected, but only a little better. A 5 day task can take 15, it cannot take less than zero. Adding up many tasks like that, the total moves forward.

This is why you give two numbers: *"probably 50 days, 80% sure in 65"*. The first is for getting organised, the second for promising.

### Build or buy

Building gives control, buying gives time. An honest comparison includes items that are usually forgotten:

$$\text{build} = \text{development} + \text{machines} + \text{people who keep it alive, forever}$$

$$\text{buy} = \text{subscription} + \text{price per use} + \text{cost of leaving}$$

Then there is a question that comes before the money: *is it what makes us different from the others?* A bank does not build its own email system. The model that decides who gets a loan, perhaps yes.

### Open jobs and waiting time

On average, the time a job spends in a team follows a simple rule, **Little's law**:

$$\text{days of waiting} = \frac{\text{open jobs}}{\text{jobs finished per day}}$$

If you open twice as many jobs and finish just as many, each takes twice as long. Not to mention that jumping from one to another slows everyone down.

## Build it

The cases and the numbers are invented, but the way of reasoning is the one you will use.

### Step 1: the 40 day plan

An assistant that answers on company documents, split into seven tasks with the most likely estimate for each. We simulate the same project a hundred thousand times. Each task has its own surprises, and some hit them all together, like a person falling ill.

```python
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
```
```text
the plan says 40 days. Finished by then: 19% of times
  50% sure: 51 days
  80% sure: 64 days
  95% sure: 79 days
```

![How long a 40 day project really takes](figures/estimate.en.svg)

*The plan adds up seven favourable cases. It is rare for them all to go well together.*

Nobody lied, and yet the plan is met one time in five. Whoever promises 40 days gives the team a poisoned gift. With these numbers the right answer is: "a first useful version in 50 days, the complete project within 64, barring surprises".

If the date cannot move, you cut the content. Deciding **what to leave out** halfway is much better than finding out on the last day.

### Step 2: choosing without fooling yourself

Three ways of getting a model, four criteria with a weight, marks from 1 to 5. The table is handy, but someone chose the weights. The `how_often` function moves them a little twenty thousand times and counts who wins.

```python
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
```
```text
API of a provider        3.56
open model on our GPUs   3.25
product ready to use     3.06
how often each one wins if we are a little wrong:
  API of a provider        72%
  open model on our GPUs   23%
  product ready to use     5%
if the data cannot leave: ['open model on our GPUs']
```

The API wins in 72 cases out of 100: it is a reasonable preference, not a certainty. If it had won 98% of the time, discussing further would have been wasted time.

The last line matters more than the whole table. If the data cannot leave the company, two options out of three vanish and the average is useless. **First the constraints, then the scores.** Asking what the constraints are, of the right people and on the first day, is one of the most valuable things you can do.

### Step 3: build or buy?

The sums over three years, month by month. Buying costs a set-up, a subscription and 2 cents per request. Building needs two people for three months, then half of one person's time forever, plus the machines.

```python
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
```
```text
small    buy 59,000, build 192,600; building pays off never
growing  buy 225,070, build 209,207; building pays off from month 35
large    buy 311,000, build 217,800; building pays off from month 7
```

![With growing traffic the lines cross](figures/buy.en.svg)

*Thirty-five months to break even: in three years prices and models will have changed several times.*

With little traffic building never pays off, and costs three times as much. With a lot of traffic it pays off from the seventh month. In between, breaking even comes so late that it is not an argument: better to buy now, keep the supplier behind an interface of your own and **set the date on which to do the sums again**.

Look at where the cost comes from: 135,000 euros out of 192,600 are people, not machines. It is the item that is almost always missing.

### Step 4: decide at once or try?

Two roads, A and B. Instinct says A, with 60% confidence. A two-week trial gives the right answer 85 times out of 100. Is it worth doing?

```python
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
```
```text
easy to undo: deciding now costs 3 days on average, trying first 11
hard to undo: deciding now costs 48 days on average, trying first 28
```

If changing your mind costs 8 days, a 10 day trial is a waste: choose and go. If it costs 120, trying almost halves the average damage. It is the table of decisions seen before, with the numbers inside.

There is a third possibility, often the best: spending a few days to **make the choice reversible**. An interface between your code and the supplier moves the decision from the second line to the first.

### Step 5: how many open jobs?

Four people, about two new requests a week, each nine days of work. Whoever has several jobs open moves from one to the other every day, and loses a third of the day picking up the thread.

```python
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
```
```text
at most  4 open: 96 finished in a year, 18 days from request to end
at most  8 open: 71 finished in a year, 42 days from request to end
at most 16 open: 68 finished in a year, 47 days from request to end
```

![Days of waiting for each limit](figures/wip.en.svg)

*Same people, same work. Only the number of things started changes.*

With one job each the team finishes 96 in a year and each request waits 18 days. With 16 open it finishes 68, and the wait rises to 47. From outside the second team looks busier: it has something going on everywhere.

Limiting open jobs is uncomfortable, because it forces you to say "not yet". It is precisely one of the things expected from whoever leads.

### Step 6: who knows what?

For each file we look at who wrote at least a fifth of the changes and still works here. In a real project the names come from `git log`.

```python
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
```
```text
billing.py  known by 0: nobody
search.py   known by 1: Ada
access.py   known by 1: Bruno
evals.py    known by 3: Ada, Bruno, Carla
api.py      known by 4: Ada, Bruno, Carla, Dario
if Ada goes on holiday, nobody knows search.py
if Bruno goes on holiday, nobody knows access.py
```

![The map of knowledge](figures/knowledge.en.svg)

*An empty row is a piece nobody knows any more. You usually find out when it breaks.*

The number of people who can be missing before a piece comes to a halt is called the **bus factor**. Here `billing.py` is already at zero, and two files depend on a single person. Documentation, which nobody reads, does not solve it: having Bruno make the next change to `search.py`, reviewed by Ada, does.

Run it: `python learn.py run 58`.

## In production

### A design doc, to copy

```markdown
# Answers on company documents
Author: Ada · Reviewers: Bruno (security), Carla (customer service) · Decision by: 14 March · Status: in review

## Problem
Customer service spends 11 hours a week looking for rules in 900 documents. We will call it solved
when 8 questions out of 10 get a correct answer with its source in under 10 seconds.

## Not included
Contracts with single customers. Answers sent to customers without a person reading them.

## Proposal
Search over the documents plus a model behind an API. (drawing) About 3,000 questions a month, 40 euros.
Access rules are applied before the search: nobody sees a passage they could not open.

## Alternatives
- Model on our own GPUs: 3 times the cost at this traffic. To reconsider above 400,000 questions a month.
- Ready-made product: does not read our access rules.

## Risks and way back
The answers are wrong: they always show the source, and a switch turns the feature off in a minute.
The provider raises its prices: it sits behind our interface, changing takes about 3 days.

## Open questions
Can personal data leave the EU? (Bruno, by 7 March)
```

Note the **numbers**: 11 hours, 8 out of 10, 10 seconds. And the section on what is *not* done, which avoids half of the discussions.

### Small decisions: ADRs

An **ADR**, *architecture decision record*, is the ten-line version, saved in Git next to the code: context, decision, consequences, date. It is never deleted: if you change your mind, you write a new one that replaces the old one.

### A code review that helps

Look at things in this order: does it solve the right problem? What happens when something goes wrong? Are there tests? Is it clear? Style comes last, and an automatic tool checks it.

| Instead of | Write |
|---|---|
| "This is wrong" | "If the list is empty, this raises an error. Shall we add a test?" |
| "Why did you do it this way?" | "I did not understand why the copy is needed. Is there a case I am missing?" |
| "Rename the variable" | "*Optional:* `price` would seem clearer to me" |
| Silence | "Nice idea to drop expired requests, I will use it too" |

Answer within one working day: a stuck change blocks a person. And if a discussion goes past four messages, talk to each other and then write down the conclusion.

### Helping others grow

- **Give problems, not instructions.** "Find a way to shorten the wait" teaches more than "add a cache here".
- **Think out loud.** Everyone sees the result, not how you get there.
- **Do not answer at once.** "What have you already tried?" and "what would you do?" are the two most useful questions.
- **Let people make mistakes where they are cheap**, and stay close where they are expensive.
- **Give credit in public**, correct in private.

### When you disagree

1. Repeat the other person's position until they say "exactly".
2. Find which **fact** you disagree on, and ask whether it can be measured.
3. If the decision is reversible, try their idea and set a date to look at it again.
4. If the decision goes against your opinion, say so once and clearly, have it written down, then **help it succeed**.

### Talking to people who are not technical

Whoever decides the budget does not need to know what an embedding is. They need: what changes for people, how much it costs, what can go wrong, what you need from them. The conclusion goes in the **first** sentence: "I propose postponing the launch by two weeks, because one answer in ten is wrong".

### The interview question

"Tell me about a disagreement", "tell me about a mistake". Prepare five or six true stories with this structure: **situation, what you had to do, what you did, the result with a number, what you would do differently**. The last part is the one that makes the difference. A mistake told well is worth more than a success told badly.

## Where it breaks

- **Being the bottleneck.** If every decision goes through you, the team moves at your speed and you do not sleep. Ask yourself every week what you could hand over.
- **The design doc written after the code.** By then it is a justification, and whoever reads it can no longer change anything.
- **Choosing a technology because it is interesting.** Wanting to learn it is legitimate, but it must be said. Every new tool is paid for over years.
- **The table with adjusted weights.** You already know who must win and you touch up the numbers. Write the weights **before** giving the marks.
- **Turning an estimate into a promise.** You said "about 40 days" and in the presentation it became "15 March". Always give the range, in writing.
- **The great rewrite.** A year with nothing new, and at the end you find the same mistakes with different names. It almost always pays to replace one piece at a time.
- **Keeping quiet about a problem so as not to disturb.** Bad news given early is information. The same news the day before delivery is trouble.

## Key terms

| Term | What it means |
|---|---|
| Design doc | A short text, written before the code, with problem, proposal and alternatives |
| ADR | The record of a single decision and its reasons |
| Stakeholder | Anyone touched by the project or able to stop it |
| 80% estimate | The time within which you finish in 8 cases out of 10 |
| Reversible decision | A choice that can be undone cheaply |
| Build or buy | The choice between making it in house and paying a supplier |
| Lock-in | How hard it is to leave a supplier |
| WIP | Jobs started and not finished, *work in progress* |
| Little's law | More open jobs, more waiting for each |
| Bus factor | How many people can be missing before a piece comes to a halt |

## Exercise: The numbers behind a decision

Write the small calculations that make a technical discussion more honest.

- **`choose`** drops the options that break a constraint and then ranks the others by weighted average. *Hint: first the constraints, then the scores. With equal scores use alphabetical order.*
- **`break_even`** finds the first month in which building has cost less than buying, adding everything up from the start. *Hint: compare the totals, not the cost of the single month.*
- **`worth_trying`** says whether it pays to run a trial before deciding. *Hint: compare the average damage of choosing at once with that of the trial plus the damage that remains, because the trial can be wrong too.*
- **`waiting_days`** applies Little's law.
- **`at_risk`** finds the files known by at most one person who is still here. *Hint: only people who wrote at least a certain share of the changes count.*
- **`review_order`** sorts the comments of a review: first those that block, then the questions, finally the optional ones. *Hint: inside each group the original order stays.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 58
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Your estimates.** For two weeks write down, before each task, how long you think it will take. At the end compute the ratio between real time and estimate, and use it in step 1. *Hint: look at the median and the worst case, not the average.*
2. **A falling price.** In step 3 the supplier halves the price per request after a year. When does building pay off with growing traffic? *Hint: multiply `requests` by a vector of prices that changes in the thirteenth month.*
3. **The real map.** Take an open source repository and build `history` from `git log --format=%an --name-only`. Which files depend on a single person? *Hint: count only the last year.*
4. **Two pages.** Write the design doc of the final project of this path, before starting it, and have someone read it. *Hint: ask "which part is the weakest?", not "do you like it?".*

**Done when** you have a design doc with numbers, at least two rejected alternatives with the reason and a way back, someone made you change something, and you can tell in three minutes about a decision of yours and what you would do differently.

## Check your understanding

**1. You add up the most likely estimates of seven tasks and get 40 days. Why is it easy to finish late?**

- **A.** People work too little
- **B.** A task can take three times as long, but never less than zero: surprises push in one direction only
- **C.** The sums are wrong

<details>
<summary>Answer</summary>

**B.** In the simulation the 40 day plan is met 19 times out of 100. To be 80% sure you need 64.

</details>

**2. A decision can be undone in a day. How do you make it?**

- **A.** Quickly: trying costs less than discussing
- **B.** With a ten-page document
- **C.** By waiting until everyone agrees

<details>
<summary>Answer</summary>

**A.** Care should be spent where going back is expensive: data formats, contracts, choices others will build on.

</details>

**3. What makes the alternatives section of a design doc useful?**

- **A.** It makes the document longer
- **B.** It shows that the proposal is the only possible one
- **C.** It explains why they were not chosen, so nobody repeats the discussion in six months

<details>
<summary>Answer</summary>

**C.** Those who come later see the result, not the reasons. If the conditions change, they will also know what to reconsider.

</details>

**4. A team of four has 16 jobs open and finishes everything late. What is the first move?**

- **A.** Hire more people
- **B.** Finish the open ones before starting others
- **C.** Ask for more precise estimates

<details>
<summary>Answer</summary>

**B.** Moving from one job to another wastes time and lengthens every wait. With a limit of 4, in the simulation you go from 47 to 18 days.

</details>

**5. In a code review you find a variable name you do not like. What do you write?**

- **A.** Nothing, or a suggestion marked as optional
- **B.** You block the change until it is renamed
- **C.** You rewrite it yourself without saying so

<details>
<summary>Answer</summary>

**A.** If every comment looks compulsory, the important one gets lost. Always separate a problem from a preference.

</details>

## Go deeper

- [Google engineering practices: how to do a code review](https://google.github.io/eng-practices/review/reviewer/)
- [Architecture decision records](https://adr.github.io/)
- [StaffEng: guides on technical leadership](https://staffeng.com/guides/)

---

[← 57. Designing a computer vision system, from the lens to the interview](../57-vision-system-design/README.md) &nbsp;·&nbsp; [Back to the course →](../../../README.md)
