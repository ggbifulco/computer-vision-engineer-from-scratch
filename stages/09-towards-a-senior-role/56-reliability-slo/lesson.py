"""Reliability: measurable promises, load and incidents

A service that works is not enough: it has to keep working. You set a target, build alarms that ring only when needed, find the point where the system collapses and learn from a fault.
https://futureintelligence.space/academy/paths/computer-vision-engineer/reliability-slo
"""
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

MONTH = 30 * 24 * 60

def minutes_down(up): return f"{up:.3%}, {(1 - up) * MONTH:4.0f} minutes down a month"

api, database, search, model = 0.9995, 0.9995, 0.999, 0.995      # availability of each piece
print("all needed:           ", minutes_down(api * database * search * model))
print("two model providers:  ", minutes_down(api * database * search * (1 - (1 - model) ** 2)))
shared = 0.2                                                     # a fifth of the faults hit both
pair = 1 - ((1 - model) * shared + ((1 - model) * (1 - shared)) ** 2)
print("the same, but related:", minutes_down(api * database * search * pair))
print("search is optional:   ", minutes_down(api * database * pair))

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
