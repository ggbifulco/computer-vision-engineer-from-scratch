"""Training pipelines: from a notebook to a reliable process

A model has to be retrained every month, by someone who is not you. You turn the notebook into seven steps that check the data, stop when something is off and publish only better models.
https://futureintelligence.space/academy/paths/computer-vision-engineer/ml-pipelines
"""
import hashlib
import numpy as np, pandas as pd

def load(month=0, n=6000):                                 # stands for a database query
    rng = np.random.default_rng(month)
    d = pd.DataFrame({"customer": np.arange(n), "age": rng.integers(18, 90, n),
                      "calls": rng.poisson(1.5, n), "bill": rng.normal(40, 12, n).round(2),
                      "plan": rng.choice(["basic", "family", "pro"], n)})
    score = 0.9 * d["calls"] - 0.03 * d["age"] + (d["plan"] == "basic") - 1.2
    d["left"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
    return d

def fingerprint(d):                                        # a short code that identifies the data
    return hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()[:10]

data = load()
print(data.head(3).to_string(index=False))
changed = data.copy()
changed.loc[0, "age"] += 1
print("same data:", fingerprint(load()) == fingerprint(data),
      "  one value changed:", fingerprint(changed) == fingerprint(data))

RULES = {"age": (16, 110), "calls": (0, 100), "bill": (-50, 500)}
PLANS = {"basic", "family", "pro"}

def check(d):
    problems = [f"column '{c}' is missing" for c in [*RULES, "plan", "left"] if c not in d]
    if problems:
        return problems
    for c, (low, high) in RULES.items():
        outside = (~d[c].dropna().between(low, high)).sum()
        if outside:
            problems.append(f"{c}: {outside} values outside {low}-{high}")
    for c, share in d.isna().mean().items():
        if share > 0.05:
            problems.append(f"{c}: {share:.0%} missing")
    if set(d["plan"].dropna()) - PLANS:
        problems.append(f"plan: unknown {sorted(set(d['plan'].dropna()) - PLANS)}")
    if len(d) < 1000:
        problems.append(f"only {len(d)} rows")
    return problems

print("good data:", check(data))
print("in months:", check(data.assign(age=data["age"] * 12)))
print("half gone:", check(data.assign(bill=data["bill"].where(data.index % 2 == 0))))
print("new name: ", check(data.rename(columns={"calls": "n_calls"})))

def exam(d):                                               # True for the customers of the exam
    code = d["customer"].map(lambda c: int(hashlib.sha256(str(c).encode()).hexdigest(), 16) % 5)
    return code == 0

more = load(n=9000)                                        # a year later: 3,000 new customers
shuffled = np.random.default_rng(0).permutation(9000) < 1800
print(f"exam: {exam(data).mean():.1%} of the customers")
print("with the hash, who changed side:", (exam(data) != exam(more)[:6000]).sum())
before = np.random.default_rng(0).permutation(6000) < 1200
print("with a random split:            ", (before != shuffled[:6000]).sum())

from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

INPUTS = ["age", "calls", "bill", "plan"]

def train(d, params):
    prepare = make_column_transformer(
        (SimpleImputer(strategy="median"), ["age", "calls", "bill"]),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["plan"]))
    model = make_pipeline(prepare, HistGradientBoostingClassifier(random_state=0, **params))
    return model.fit(d[INPUTS], d["left"])

def evaluate(model, d):
    return average_precision_score(d["left"], model.predict_proba(d[INPUTS])[:, 1])

side = exam(data)
first, second = (evaluate(train(data[~side], {"max_iter": 60}), data[side]) for _ in range(2))
print(f"{first:.4f} and {second:.4f}: trained twice, same result: {first == second}")
print(f"answering at random: {data[side]['left'].mean():.4f}")

import json, os, pathlib, tempfile
import joblib

store = pathlib.Path(tempfile.mkdtemp())                   # the folder of the approved models

def save(model, sheet):
    temporary = store / "writing.joblib"
    joblib.dump(model, temporary)
    os.replace(temporary, store / "model.joblib")          # all or nothing: never half a file
    (store / "sheet.json").write_text(json.dumps(sheet, indent=1))

def decide(new, d, min_gain=0.002):
    if not (store / "model.joblib").exists():
        return True, "first model"
    old, new = evaluate(joblib.load(store / "model.joblib"), d), evaluate(new, d)
    return new > old + min_gain, f"new {new:.3f}, in production {old:.3f}, same exam"

print(decide(train(data[~side], {"max_iter": 60}), data[side]))

def run(d, params):
    problems = check(d)
    if problems:
        return "STOPPED   " + "; ".join(problems)
    side = exam(d)
    model = train(d[~side], params)
    good, reason = decide(model, d[side])
    if not good:
        return "REJECTED  " + reason
    save(model, {"score": round(evaluate(model, d[side]), 4), "params": params,
                 "rows": len(d), "data": fingerprint(d)})
    return "APPROVED  " + reason

print(run(data, {"max_iter": 3}))
print(run(data, {"max_iter": 60, "learning_rate": 0.05}))
print(run(data, {"max_iter": 60, "learning_rate": 0.05}))
print(run(data.assign(age=data["age"] * 12), {"max_iter": 60}))
print((store / "sheet.json").read_text())

warehouse = []                                             # a table where results are written

def publish(day, rows, append):
    if not append:
        warehouse[:] = [r for r in warehouse if r[0] != day]   # first remove that day
    warehouse.extend((day, r) for r in rows)

for append in (True, False):
    warehouse.clear()
    publish("Monday", range(100), append)
    publish("Monday", range(100), append)                  # it had failed halfway: run it again
    print("adding:      " if append else "overwriting: ", len(warehouse), "rows for 100 customers")
