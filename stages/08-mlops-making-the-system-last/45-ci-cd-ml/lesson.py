"""CI/CD for machine learning: releasing without fear

A model can have a better metric and behave worse. You build the automatic checks that find it out before the customers do: tests on the code, on behaviour, on groups and on the exact version.
https://futureintelligence.space/academy/paths/computer-vision-engineer/ci-cd-ml
"""
import numpy as np, pandas as pd
rng = np.random.default_rng(0)

def debt_ratio(debt, income):                              # one feature of a loan model
    """Monthly debt divided by monthly income, between 0 and 1. No income: 1, the worst case."""
    if not income > 0:
        return 1.0
    return min(max(debt / income, 0.0), 1.0)

def test_normal_case():   assert debt_ratio(500, 2000) == 0.25
def test_no_income():     assert debt_ratio(500, 0) == 1.0
def test_missing():       assert debt_ratio(500, float("nan")) == 1.0
def test_never_above_1(): assert debt_ratio(9000, 1000) == 1.0

def run_tests():                                           # what pytest does, in four lines
    for name, test in [(n, f) for n, f in globals().items() if n.startswith("test_")]:
        try: test(); print("PASS", name)
        except AssertionError as error: print("FAIL", name, error)

run_tests()

from sklearn.ensemble import HistGradientBoostingClassifier

def loans(n):
    d = pd.DataFrame({"debt": rng.uniform(0, 1, n), "income": rng.normal(0, 1, n),
                      "postcode": rng.integers(0, 50, n), "young": rng.random(n) < 0.1})
    unfair = (d["postcode"] < 5) * 1.5                     # in the past some areas were penalised
    risk = 3 * d["debt"] - d["income"] - 1.5 + unfair
    d["late"] = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)
    return d

def fit(d, columns, **settings):
    model = HistGradientBoostingClassifier(random_state=0, **settings).fit(d[columns], d["late"])
    return lambda q: model.predict_proba(q[columns])[:, 1]

past, exam = loans(12_000), loans(4000)
live = fit(past, ["debt", "income"], max_iter=15, monotonic_cst={"debt": 1})
new = fit(past, ["debt", "income", "postcode"], max_iter=80)
accuracy = lambda model, d: ((model(d) > 0.5) == d["late"]).mean()
print(f"accuracy: live {accuracy(live, exam):.1%}, new {accuracy(new, exam):.1%}")

def behaviour(model, d):
    moved = d.assign(postcode=rng.permutation(d["postcode"]))   # same person, other address
    more = d.assign(debt=(d["debt"] + 0.2).clip(upper=1))       # same person, more debt
    sure = pd.DataFrame({"debt": [0.0, 1.0], "income": [2.0, -2.0], "postcode": 20, "young": False})
    safe, risky = model(sure)
    return {"address does not matter": np.abs(model(moved) - model(d)).max() < 0.05,
            "more debt, never less risk": (model(more) < model(d) - 0.02).mean() < 0.01,
            "two obvious cases": safe < 0.2 and risky > 0.8}

for name, model in (("live", live), ("new", new)):
    print(name, {k: "ok" if passed else "NO" for k, passed in behaviour(model, exam).items()})

def worst_drop(live_ok, new_ok, z=1.64):                   # how much worse could it really be?
    d = live_ok.astype(float) - new_ok
    return d.mean() + z * d.std(ddof=1) / np.sqrt(len(d))

right = lambda model, d: ((model(d) > 0.5) == d["late"]).to_numpy()
fair = fit(past, ["debt", "income"], max_iter=40, monotonic_cst={"debt": 1})
for n in (100, 1000, 4000):
    d = exam[:n]
    a, b = right(live, d), right(fair, d)
    print(f"{n:4d} cases: measured {a.mean() - b.mean():+.1%}, at worst {worst_drop(a, b):+.1%}")

def spoiled(d):                                            # a bug only for the young: wrong income
    return fair(d.assign(income=d["income"].where(~d["young"], 5.0)))

a, b = right(live, exam), right(spoiled, exam)
print(f"overall: from {a.mean():.1%} to {b.mean():.1%}")
for young in (False, True):
    m = (exam["young"] == young).to_numpy()
    print(f"{'young' if young else 'others':6s} ({m.sum():4d}): "
          f"from {a[m].mean():.1%} to {b[m].mean():.1%}")

def gate(new, live, d):
    a, b = right(live, d), right(new, d)
    reasons = [name for name, passed in behaviour(new, d).items() if not passed]
    if worst_drop(a, b) > 0.02:
        reasons.append(f"could be {worst_drop(a, b):.1%} worse")
    for young in (False, True):
        m = (d["young"] == young).to_numpy()
        if a[m].mean() - b[m].mean() > 0.05:
            name = "the young" if young else "the others"
            reasons.append(f"{name} lose {a[m].mean() - b[m].mean():.0%}")
    return reasons

for name, model in (("with the postcode", new), ("wrong for the young", spoiled), ("fair", fair)):
    reasons = gate(model, live, exam)
    print(f"{name:19s} {'BLOCKED: ' + '; '.join(reasons) if reasons else 'RELEASE'}")

import hashlib, json

def bundle(**parts):                                       # everything that decides an answer
    prints = {k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()[:8]
              for k, v in parts.items()}
    prints["release"] = hashlib.sha256(json.dumps(prints).encode()).hexdigest()[:8]
    return prints

tested = bundle(code="commit 41c9e02", model="weights v7", threshold=0.5, libraries="sklearn 1.9")
online = bundle(code="commit 41c9e02", model="weights v7", threshold=0.4, libraries="sklearn 1.9")
print("same release:", tested["release"] == online["release"])
print("different:", [k for k in tested if tested[k] != online[k] and k != "release"])
