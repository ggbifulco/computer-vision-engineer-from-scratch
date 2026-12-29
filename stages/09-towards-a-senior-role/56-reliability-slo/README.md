[Computer Vision Engineer from scratch](../../../README.md) / [Towards a senior role](../README.md)

# Reliability: measurable promises, load and incidents

A service that works is not enough: it has to keep working. You set a target, build alarms that ring only when needed, find the point where the system collapses and learn from a fault.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/56-reliability-slo/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/reliability-slo)

## Why you need it

An app that answers a shop's customers has been online for six months. Management asks: "is it reliable?". Whoever wrote it says yes. Customer service says no. They are both right, because nobody ever said **what reliable means**.

Then a difficult Monday comes. The model's service slows down for ten seconds, people reload the page, traffic triples. The model is fast again, but the app stays down for an hour. The fault lasted ten seconds, the disaster sixty minutes.

Writing a service that works is the first step. The second is making it keep working when things go wrong, and that is usually the responsibility of the more experienced people. In an interview for a senior role the questions are these: *what do you promise? how much load can it take? how do you find out? what do you do when it falls over?*

In this lesson you answer with numbers, simulating a month in the life of a service.

## How it works

### From a word to a measure

Three acronyms you will hear everywhere:

| Acronym | Means | Example |
|---|---|---|
| **SLI**, indicator | What you measure | The percentage of correct answers within 2 seconds |
| **SLO**, objective | The value you want to reach | 99.9% over 30 days |
| **SLA**, agreement | What happens if you miss it | A 10% refund to the customer |

The indicator must be chosen from the point of view of the people who use the service. "The CPU is at 60%" interests nobody. "Out of a thousand questions, 999 got an answer" does.

$$\text{SLI} = \frac{\text{requests that went well}}{\text{total requests}}$$

### 100% is the wrong target

Every extra nine costs a lot. Here is how many minutes of downtime a month each level allows:

| Target | Downtime allowed in 30 days |
|---|---|
| 99% | 7 hours and 12 minutes |
| 99.9% | 43 minutes |
| 99.99% | 4 minutes |
| 99.999% | 26 seconds |

With four minutes a month nobody has the time to switch on a laptop: the system must recover by itself. And someone using your app from a phone on a train would not notice the difference.

What is left between the target and 100% is called the **error budget**:

$$\text{budget} = (1 - \text{SLO}) \cdot \text{requests}$$

That is: with a million requests and a 99.9% target, you can get a thousand wrong. It changes the way people discuss. Those who want to release and those who want stability no longer argue by feeling: **if there is budget you release, if it is gone you stop and fix.**

### An alarm must mean "get up"

An alarm that rings for nothing is ignored, even on the day it is true. A good alarm does not look at the errors themselves, but at **how fast you are using up the budget**. This speed is called the **burn rate**:

$$\text{burn rate} = \frac{\text{percentage of errors now}}{1 - \text{SLO}}$$

At burn rate 1 the budget runs out exactly at the end of the month. At 14 it is gone in about two days: you must get up now. At 3 it is gone in ten days: you look at it tomorrow morning.

### Why a crowded service becomes slow

Think of a supermarket checkout. If a customer arrives every two minutes and serving them takes one, the checkout works half the time. And yet every now and then two customers arrive together and one waits. When the checkout is 95% busy, a small group is enough and the queue never clears.

The formula, for a single checkout and random arrivals, is

$$\text{total time} = \frac{\text{service time}}{1 - \text{busy share}}$$

At 50% busy the time doubles, at 90% it becomes ten times as long, at 99% a hundred times. This is why a healthy system does **not** work at 100%: the margin is there to absorb the peaks.

### The circle that does not break

![The fault ends, the circle does not](figures/loop.en.svg)

*Each step feeds the next. Once the cause is gone, the circle keeps turning on its own.*

Trying again after an error, that is, a **retry**, always looks like a good idea. When the problem is load, though, each retry adds load. Meanwhile the server is working on the questions of people who have already left. This kind of fault is called **metastable**: it takes a push to get in, and then you do not get out without stepping in.

## Build it

### Step 1: a month of requests

We simulate 30 days, minute by minute, with more traffic by day and less by night. We add two very different faults: 25 minutes in which 60% of the requests fail, and three days in which 0.35% fail.

```python
import numpy as np

rng = np.random.default_rng(0)
DAYS, MINUTES = 30, 30 * 24 * 60
hour = np.arange(MINUTES) / 60 % 24
requests = rng.poisson(200 + 150 * np.sin((hour - 9) / 24 * 2 * np.pi))   # more by day

broken = np.full(MINUTES, 0.0002)                                # a few errors are always there
broken[9 * 1440 + 600:9 * 1440 + 625] = 0.60                     # day 10: 25 minutes, serious
broken[20 * 1440:23 * 1440] = 0.0035                             # days 21-23: small but constant
errors = rng.binomial(requests, broken)

SLO = 0.999                                                      # the promise: 99.9% good answers
budget = (1 - SLO) * requests.sum()
good = 1 - errors.sum() / requests.sum()
print(f"{requests.sum():,} requests, {errors.sum():,} errors: {good:.3%} good answers")
print(f"budget {budget:,.0f} errors, used {errors.sum() / budget:.0%}")
for name, a, b in (("the 25 minutes", 13560, 13585), ("the 3 slow days", 28800, 33120)):
    print(f"  {name}: {errors[a:b].sum():,} errors, {errors[a:b].sum() / budget:.0%} of it")
```
```text
8,635,571 requests, 8,295 errors: 99.904% good answers
budget 8,636 errors, used 96%
  the 25 minutes: 3,748 errors, 43% of it
  the 3 slow days: 3,013 errors, 35% of it
```

![The budget left, day by day](figures/budget.en.svg)

*Everyone remembers the first fault. Nobody noticed the second, and it took away almost as much.*

The promise is kept by a hair: 99.904% against 99.9%. 96% of the budget is spent. Look at the last two lines: three days of small errors cost almost as much as half an hour of disaster. Without a budget to watch, you would never have looked for them.

### Step 2: three alarms compared

The first rings every time a minute goes over 0.1% errors. The other two look at the burn rate over two windows together: the long one says that the problem is serious, the short one that it is **still going on**.

```python
def burn(window):
    """How many times faster than allowed the budget is being spent, over the last minutes"""
    e, r = (np.convolve(x, np.ones(window))[:MINUTES] for x in (errors, requests))
    return e / r / (1 - SLO)

def alarms(on):
    """Minutes at which the alarm starts ringing; it can ring again only after an hour of quiet"""
    starts, last = [], -10**9
    for m in np.flatnonzero(on):
        if m - last > 60: starts.append(m)
        last = m
    return starts

def clock(m): return f"day {m // 1440 + 1} {m % 1440 // 60:02}:{m % 60:02}"

rules = {"every bad minute": errors / requests > 1 - SLO,
         "fast (14x, last hour)": (burn(60) > 14.4) & (burn(5) > 14.4),
         "slow (3x, last day)": (burn(1440) > 3) & (burn(120) > 3)}
for name, on in rules.items():
    s = alarms(on)
    true = [m for m in s if broken[max(m - 5, 0):m + 1].max() > 0.001]
    print(f"{name:22} {len(s):3} alarms, {len(s) - len(true):3} for nothing. True ones:",
          ", ".join(map(clock, true)))
```
```text
every bad minute       143 alarms, 142 for nothing. True ones: day 10 10:00
fast (14x, last hour)    1 alarms,   0 for nothing. True ones: day 10 10:01
slow (3x, last day)      3 alarms,   0 for nothing. True ones: day 10 10:05, day 21 19:53, day 22 05:02
```

The first alarm rings 143 times in a month, 142 of them for nothing: at night, with 50 requests a minute, a single error is enough to cross the threshold. It did not even report the three difficult days, because when they started it was already ringing.

The other two are never wrong. The **fast** one finds the serious fault in one minute. The **slow** one also finds the silent problem of day 21, after about twenty hours. They are the right kinds of slow: the first wakes someone up, the second opens a ticket.

### Step 3: where is the knee?

Four workers, each taking a tenth of a second on average. In theory 40 requests per second. We increase the traffic and look at two numbers: the time within which half of the requests are answered (**p50**) and the time within which 99% are (**p99**).

```python
def service(rate, workers=4, mean=0.1, n=40_000, seed=1):
    """Requests arrive at random and take the first free worker. Seconds from arrival to answer"""
    g = np.random.default_rng(seed)
    arrive, work = np.cumsum(g.exponential(1 / rate, n)), g.exponential(mean, n)
    free, took = np.zeros(workers), np.empty(n)
    for i in range(n):
        w = free.argmin()
        free[w] = max(free[w], arrive[i]) + work[i]
        took[i] = free[w] - arrive[i]
    return took

print("4 workers, 0.1 s each: at most 40 requests per second")
curve = {}
for rate in (10, 20, 28, 32, 36, 38, 39):
    t = service(rate)
    curve[rate] = np.median(t), np.quantile(t, 0.99)
    print(f"{rate}/s, busy {rate / 40:.0%}: half within {curve[rate][0]:.2f} s, "
          f"99% within {curve[rate][1]:.2f} s")
```
```text
4 workers, 0.1 s each: at most 40 requests per second
10/s, busy 25%: half within 0.07 s, 99% within 0.46 s
20/s, busy 50%: half within 0.08 s, 99% within 0.47 s
28/s, busy 70%: half within 0.10 s, 99% within 0.54 s
32/s, busy 80%: half within 0.13 s, 99% within 0.66 s
36/s, busy 90%: half within 0.22 s, 99% within 1.08 s
38/s, busy 95%: half within 0.38 s, 99% within 1.60 s
39/s, busy 98%: half within 0.61 s, 99% within 2.17 s
```

![The knee of the curve](figures/knee.en.svg)

*Up to 70% almost nothing happens. Then the curve shoots up.*

From 28 to 38 requests per second traffic grows by a third, and the wait of the slowest triples. The number to take home is not 40, the theoretical maximum, but **32**: the load above which it pays to add machines.

The average hides all this. If each page makes 20 requests, about one page in five meets at least one from the slowest 1%: p99 is a common experience.

### Step 4: the load test that lies

You try the service with 20 fake users. Each sends a question, waits for the answer and sends another. At second 20 the server freezes for 10 seconds. Then you repeat with a fixed pace of 20 questions per second, which arrive regardless.

```python
def polite_test(users=20, freeze=10.0, length=60.0):
    """Each user waits for an answer before asking again. The server freezes at 20 s"""
    took = []
    for u in range(users):
        now = u * 0.05
        while now < length:
            done = (20 + freeze if 20 <= now < 20 + freeze else now) + 0.1
            took.append(done - now)
            now = max(done, now + 1)                             # at most one question per second
    return np.array(took)

def steady_test(rate=20, freeze=10.0, length=60.0):
    """Requests arrive at a fixed pace, whether or not the server answers"""
    now = np.arange(0, length, 1 / rate)
    return np.where((now >= 20) & (now < 20 + freeze), 20 + freeze + 0.1 - now, 0.1)

for name, t in (("polite", polite_test()), ("steady", steady_test())):
    print(f"{name}: {len(t)} requests, {np.mean(t > 1):.1%} above one second, "
          f"95% within {np.quantile(t, 0.95):.1f} s")
```
```text
polite: 1020 requests, 2.0% above one second, 95% within 0.1 s
steady: 1200 requests, 15.2% above one second, 95% within 7.1 s
```

Same server, same freeze. The first test says that 95% of the answers arrive in 0.1 seconds, the second that it takes 7.1 seconds. The first is too polite: when the server stops, it stops asking, and precisely the worst moment is left almost without measurements. This mistake has a name, **coordinated omission**.

Real people do not coordinate with your server. When you choose a tool, check that it can send requests at a **fixed pace**, often called *open model* or *constant arrival rate*.

### Step 5: ten seconds of fault

The service receives 80 requests per second and can handle 100. From second 60 to 70 it handles only 20. Whoever waits more than 2 seconds gives up. We try five ways of reacting.

```python
from collections import deque

def storm(retries=3, wait=0.0, share=1.0, drop_old=False, seconds=240):
    """80 requests/s, room for 100. From second 60 to 70 the room falls to 20. Patience: 2 s"""
    g, tick, patience = np.random.default_rng(2), 0.1, 2.0
    queue, later, credit = deque(), [], 0.0                      # a request is (arrived, attempt)
    useful = np.zeros(seconds)
    for k in range(int(seconds / tick)):
        now = k * tick
        fresh = g.poisson(80 * tick)
        credit += fresh * share                                  # how many retries are allowed
        queue.extend([(now, 0)] * fresh + [(now, n) for at, n in later if at <= now])
        later = [r for r in later if r[0] > now]
        room = (20 if 60 <= now < 70 else 100) * tick
        while room >= 1 and queue:
            arrived, _ = queue.popleft()
            late = now - arrived > patience                      # the user has already left
            if late and drop_old: continue                       # throwing it away costs nothing
            room -= 1                                            # a ghost costs like the others
            useful[int(now + 1e-9)] += not late
        for arrived, n in queue:                                 # who has just lost patience?
            if now - arrived <= patience: break
            if now - arrived <= patience + tick and n < retries and credit >= 1:
                credit -= 1
                later.append((now + wait * 2 ** n * g.uniform(0.5, 1.5), n + 1))
    return useful

ways = {"no retries": dict(retries=0), "three retries at once": {},
        "three, waiting longer": dict(wait=1.0),
        "retries only 10%": dict(wait=1.0, share=0.1), "old ones dropped": dict(drop_old=True)}
stories = {name: storm(**kw) for name, kw in ways.items()}
print("useful answers per second      before  +30 s  +2.5 min")
for name, u in stories.items():
    print(f"{name:30} {u[40:60].mean():6.0f} {u[90:110].mean():6.0f} {u[210:230].mean():9.0f}")
```
```text
useful answers per second      before  +30 s  +2.5 min
no retries                         81     78        81
three retries at once              81      0         0
three, waiting longer              81      0         0
retries only 10%                   81      0        80
old ones dropped                   81     76        81
```

![The same fault with three strategies](figures/storm.en.svg)

*The dark band is the fault. With three retries the service never comes back.*

Let us read the lines:

- **Three immediate retries:** after two and a half minutes the service is still at zero. Each question becomes four, 320 per second against 100.
- **Waiting longer between retries** changes nothing: the questions move in time, but there are still four times as many.
- **Retries on at most 10% of the traffic:** it recovers, but takes more than a minute to clear the queue.
- **Dropping expired requests:** it recovers at once, because the server only works for those who are still waiting.

The last two are used together. The first is called a **retry budget**. For the second you pass the deadline along with the request, so each service knows when it is no longer worth answering.

### Step 6: how much can you promise?

The app depends on its own API, the database, the search and the model provider. If it needs them all, the availabilities multiply:

$$A = A_1 \cdot A_2 \cdot A_3 \cdot A_4$$

```python
MONTH = 30 * 24 * 60

def minutes_down(up): return f"{up:.3%}, {(1 - up) * MONTH:4.0f} minutes down a month"

api, database, search, model = 0.9995, 0.9995, 0.999, 0.995      # availability of each piece
print("all needed:           ", minutes_down(api * database * search * model))
print("two model providers:  ", minutes_down(api * database * search * (1 - (1 - model) ** 2)))
shared = 0.2                                                     # a fifth of the faults hit both
pair = 1 - ((1 - model) * shared + ((1 - model) * (1 - shared)) ** 2)
print("the same, but related:", minutes_down(api * database * search * pair))
print("search is optional:   ", minutes_down(api * database * pair))
```
```text
all needed:            99.301%,  302 minutes down a month
two model providers:   99.798%,   87 minutes down a month
the same, but related: 99.699%,  130 minutes down a month
search is optional:    99.799%,   87 minutes down a month
```

![Minutes of downtime per month](figures/chain.en.svg)

*A second provider helps. Making a piece optional helps too, and costs nothing.*

With every piece compulsory you can expect 302 minutes of downtime a month: promising 43 would be a lie. A second provider reduces this a lot, but not as much as the naive calculation says. If the two use the same data centre, sometimes they fail together: here a fifth of shared faults is enough to go from 87 to 130 minutes.

The last line is the most interesting. If the search does not answer, the app can answer anyway, warning that the answer is not up to date. It is called **graceful degradation**: better a reduced service than no service.

### Step 7: where did 57 minutes go?

The difficult Monday, rewritten as a sequence of times.

```python
story = [("10:00", "a release changes the timeout from 2 to 30 seconds", "start"),
         ("10:12", "the model provider slows down, the queue grows", "users notice"),
         ("10:31", "a customer writes to support", "we know"),
         ("10:38", "the person on call opens the laptop", ""),
         ("11:05", "someone remembers the release", "cause found"),
         ("11:09", "rollback done, errors stop", "over")]

def minutes(t): return int(t[:2]) * 60 + int(t[3:])

at = {mark: minutes(t) for t, _, mark in story if mark}
steps = ["users notice", "we know", "cause found", "over"]
total = at["over"] - at["users notice"]
for a, b in zip(steps, steps[1:]):
    print(f"{a:12} -> {b:12} {at[b] - at[a]:3} minutes, {(at[b] - at[a]) / total:.0%}")
waited = at["we know"] - at["users notice"]
print(f"with the fast alarm of step 2: {total - waited + 1} minutes instead of {total}")
```
```text
users notice -> we know       19 minutes, 33%
we know      -> cause found   34 minutes, 60%
cause found  -> over           4 minutes, 7%
with the fast alarm of step 2: 39 minutes instead of 57
```

![The 57 minutes, one by one](figures/timeline.en.svg)

*Fixing it took four minutes. All the rest was spent understanding.*

It is almost always like this: the fix is quick, the time goes before it. This is why the most useful actions are a better alarm and a simple rule: **if something breaks after a release, first go back and then look for the cause.**

Run it: `python learn.py run 56`.

## In production

### Choosing the SLOs

1. List the two or three things people do with the service. Each has its own target.
2. For a month, measure what you get **today**. Starting from an invented number is useless.
3. Set the target a little below what you already reach, and write down what happens when the budget runs out. Have it signed by whoever decides the priorities.
4. If nobody complains when you miss the target, it was too high. If people complain and the target is met, you are measuring the wrong thing.

For an app with an LLM you need at least two more indicators: the **time to first token**, which is what people feel, and **quality**, for example the percentage of answers with a valid source. A service that quickly answers wrong things is broken, even if the dashboard is green.

### Alarms in Prometheus

The fast rule of step 2, in the language of Prometheus. The percentages are computed from a counter of requests:

```yaml
groups:
  - name: chat-slo
    rules:
      - alert: BudgetBurningFast
        expr: |
          sum(rate(http_requests_total{app="chat", code=~"5.."}[1h])) / sum(rate(http_requests_total{app="chat"}[1h])) > 14.4 * 0.001
          and
          sum(rate(http_requests_total{app="chat", code=~"5.."}[5m])) / sum(rate(http_requests_total{app="chat"}[5m])) > 14.4 * 0.001
        labels: {severity: page}
        annotations:
          summary: "At this pace the monthly error budget is gone in two days"
          runbook: "https://wiki.example.com/chat/errors"
```

Each alarm carries a **runbook**, the page that says what to check and what to do. Someone woken up at three in the morning is not at their best.

### A load test with k6

```javascript
import http from 'k6/http';

export const options = {
  scenarios: {
    steady: {
      executor: 'ramping-arrival-rate',   // fixed pace: does not slow down with the server
      startRate: 10, timeUnit: '1s', preAllocatedVUs: 200,
      stages: [{ target: 40, duration: '10m' }],
    },
  },
  thresholds: { http_req_duration: ['p(99)<2000'], http_req_failed: ['rate<0.001'] },
};

export default function () { http.post('https://staging.example.com/ask', JSON.stringify({ q: 'Where is my order?' })); }
```

You run it on a test environment, with data similar to the real data, and with the permission of whoever runs the services involved. If there is a paid model behind it, first work out how much the test costs.

### The defences, in order

| Defence | What it does |
|---|---|
| **Timeout** on every call | Nobody waits forever |
| Few **retries**, with a random wait and a budget | Gets past small hiccups without making big ones worse |
| **Idempotency** | Repeating a request does not charge twice |
| **Circuit breaker** | After many errors it stops calling for a while |
| **Load shedding** | Above a limit it refuses at once, instead of slowing everyone down |
| **Isolation** | A noisy customer does not use up the others' resources |

The random wait, called **jitter**, prevents everyone from trying again at the same instant.

### During an incident

You need three roles, even if there are two people: one who **coordinates** and decides, one who **steps in**, one who **communicates** with the rest of the company and with customers. The priorities always come in this order: stop the damage, understand, fix properly.

### The postmortem

It is written within a few days and answers five points:

1. **Impact**: how many people, for how long, how much budget.
2. **Timeline**, with the times, as in step 7.
3. **Conditions** that made the fault possible. There is usually more than one: the wrong timeout, the missing test, the slow alarm.
4. **What worked**, so as not to lose it.
5. **Actions**, each with a name and a date.

It is **blameless**: you write "the configuration allowed a 30 second timeout", not "Bruno got it wrong". This is not kindness. If people are afraid, they hide the information you need.

## Where it breaks

- **Promising 99.99% because it sounds good.** Every nine needs double machines, night shifts and slower releases. First ask how much an hour of downtime costs.
- **An alarm for every metric.** High CPU, high memory, full disk: if nobody feels it, it is not an emergency. Wake people up only for what users feel.
- **Retries at every level.** The browser tries three times, the API three, the library three: one question generates 27 or more. Retry in a single place.
- **Looking only at the average.** 98% of the answers in 0.1 seconds and 2% in 20 make an average of half a second, and one person in fifty who never comes back.
- **The fallback model never tried.** On the day of the fault you find out that the key has expired. Switch off the main provider on purpose once a month, during working hours.
- **A health check that lies.** It says "I am fine" because the process is alive, while the database does not answer. But if it also checks optional services, a small fault switches off all the copies together.
- **A postmortem with twenty actions.** Nobody will do any of them. Choose three and follow those.

## Key terms

| Term | What it means |
|---|---|
| SLI | The measure of how well the service works for its users |
| SLO | The value that measure must reach |
| SLA | The contract with the customer, with its consequences |
| Error budget | The errors allowed before missing the target |
| Burn rate | How fast the budget is being used up |
| p50, p99 | The times within which 50% and 99% of the requests are answered |
| Retry | A new attempt after an error |
| Jitter | A random wait, so that not everyone tries again together |
| Metastable fault | A jam that goes on even when the cause is gone |
| Load shedding | Refusing part of the traffic to save the rest |
| Graceful degradation | Offering a reduced service instead of stopping |
| Runbook | The instructions for whoever answers an alarm |
| Postmortem | The written analysis of an incident, without blame |

## Exercise: The guardian of a service

Write the calculations and the defences that keep a service standing.

- **`budget_left`** says what share of the error budget is left. *Hint: it can be negative, if you have already missed the target.*
- **`burn_rate`** says how many times faster than allowed you are using up the budget. *Hint: with zero requests you are not using anything.*
- **`should_page`** decides whether to wake someone up: the burn rate must be above the threshold both in the long window and in the short one. *Hint: the short window avoids ringing for a problem that is already over.*
- **`percentile`** computes p50, p99 and so on. *Hint: sort the times and take the one in position `ceil(q * n)`, counting from 1.*
- **`availability`** combines compulsory pieces and backup groups. *Hint: a group is down only if all its members are down.*
- **`RetryBudget`** allows retries only up to a certain share of the traffic. *Hint: every new request adds a little credit, every retry takes away 1. The credit has a maximum, otherwise after a quiet night too much piles up.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 56
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Another target.** In step 1 set the SLO to 99.5% and then to 99.95%. How much budget was spent? *Hint: you only need to change `SLO`, but the alarms of step 2 change with it.*
2. **More machines.** In step 3 double the workers and the traffic. Does the knee stay at 80%? *Hint: a large group absorbs peaks better, so it can work busier.*
3. **The circuit breaker.** In step 5 add a rule: if in the last second more than half of the answers were late, refuse new requests at once for 5 seconds. *Hint: compare it with "old ones dropped".*
4. **Your postmortem.** Choose a real fault, yours or one a company described in public, and write the timeline with the times. *Hint: compute the percentages as in step 7. Where did the time go?*

**Done when** a service of yours has two written SLOs, an alarm you made ring on purpose, a fixed-pace load test that says where the knee is, and survives ten seconds of fault, recovering by itself within a minute.

## Check your understanding

**1. Your target is 99.9% correct answers per month. What is the error budget?**

- **A.** The money set aside for faults
- **B.** The 0.1% of requests you can get wrong without breaking the promise
- **C.** The number of open bugs

<details>
<summary>Answer</summary>

**B.** It is an amount you spend. As long as some is left you can release new things; when it runs out, you work on stability.

</details>

**2. A service is 95% busy and on average answers quickly. Why worry?**

- **A.** Because waiting times grow very fast near 100%, starting with the unluckiest people
- **B.** Because it uses too much electricity
- **C.** There is no reason

<details>
<summary>Answer</summary>

**A.** From 80% to 95% requests grow only a little, but in the simulation the slowest 1% goes from 0.66 to 1.60 seconds.

</details>

**3. The fault ended a minute ago, but the service does not recover. What is the most likely cause?**

- **A.** The monitoring is broken
- **B.** Retries: the server is working on requests nobody is waiting for any more
- **C.** The model must be retrained

<details>
<summary>Answer</summary>

**B.** Those who give up try again, traffic triples and the queue never empties. You need a limit on retries and to drop expired requests.

</details>

**4. Your app uses four services, each available 99.9% of the time, and it needs all of them. What availability can you promise?**

- **A.** 99.9%
- **B.** 99.99%
- **C.** About 99.6%

<details>
<summary>Answer</summary>

**C.** The probabilities multiply: 0.999 times itself four times is 0.996. Every compulsory dependency lowers the total.

</details>

**5. What is a postmortem for?**

- **A.** To find the guilty person
- **B.** To understand which conditions allowed the fault and what to change
- **C.** To apologise to the customers

<details>
<summary>Answer</summary>

**B.** If the person who makes a mistake is punished, next time nobody will talk. A human error is the starting point, not the conclusion.

</details>

## Go deeper

- [Google SRE book: service level objectives](https://sre.google/sre-book/service-level-objectives/)
- [Google SRE workbook: alerting on SLOs](https://sre.google/workbook/alerting-on-slos/)
- [AWS: timeouts, retries and backoff with jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/)

---

[← 55. Profiling: where time and memory go, on CPU and GPU](../55-profiling-performance/README.md) &nbsp;·&nbsp; [57. Designing a computer vision system, from the lens to the interview →](../57-vision-system-design/README.md)
