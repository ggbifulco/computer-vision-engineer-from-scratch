"""Model serving: making a model available to an app

A model saved in a file is of no use to anyone. You build a service that receives requests, rejects wrong ones, tries a new version without risk and goes back in a few seconds.
https://futureintelligence.space/academy/paths/computer-vision-engineer/model-serving
"""
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier

rng = np.random.default_rng(0)
X = np.column_stack([rng.integers(18, 90, 4000), rng.uniform(0, 5000, 4000)])   # age, balance
y = (X[:, 0] / 90 - X[:, 1] / 5000 + rng.normal(0, 0.2, 4000) > 0).astype(int)
v1 = RandomForestClassifier(20, random_state=0).fit(X[:300], y[:300])
v2 = RandomForestClassifier(100, random_state=0).fit(X[:3000], y[:3000])

def seconds(work):
    start = time.perf_counter()
    work()
    return time.perf_counter() - start

one_by_one = seconds(lambda: [v2.predict_proba(row[None]) for row in X[:200]]) / 200
together = seconds(lambda: v2.predict_proba(X)) / len(X)
print("one customer at a time is", "more than 50" if one_by_one > 50 * together else "a few",
      "times slower per customer")

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field

class Customer(BaseModel):                                 # what we accept
    model_config = ConfigDict(extra="forbid")              # unknown fields are an error
    customer: int
    age: int = Field(ge=16, le=110)
    balance: float = Field(ge=-100_000, le=10_000_000)

class Answer(BaseModel):                                   # what we promise to return
    probability: float
    version: str

def score(model, c): return float(model.predict_proba([[c.age, c.balance]])[0, 1])

app = FastAPI()

@app.post("/predict")
def predict(c: Customer) -> Answer:
    return Answer(probability=round(score(v1, c), 3), version="v1")

web = TestClient(app)                                      # calls the service without a network
print(web.post("/predict", json={"customer": 1, "age": 70, "balance": 300}).json())
for wrong in ({"age": 700, "balance": 300}, {"age": 70, "balanse": 300}):
    r = web.post("/predict", json={"customer": 1} | wrong)
    print(r.status_code, [(e["loc"][-1], e["msg"]) for e in r.json()["detail"]])

import io, joblib
file = io.BytesIO()
joblib.dump(v2, file)                                      # the model as it would be on disk
size = file.tell() / 1e6

def load():
    file.seek(0)
    return joblib.load(file)

loading, answering = min(seconds(load) for _ in range(5)), one_by_one
print(f"the file weighs {size:.0f} MB")
print("loading it at every request would at least double the time:", loading > answering)

from contextlib import asynccontextmanager
from fastapi import HTTPException

MODELS, SHADOW = {}, []

@asynccontextmanager
async def lifespan(app):
    MODELS.update(live=("v1", v1), shadow=("v2", v2))      # once, before the first request
    yield
    MODELS.clear()                                         # when the service shuts down

app = FastAPI(lifespan=lifespan)

@app.get("/live")
def live(): return {"ok": True}                            # is the process alive?

@app.get("/ready")
def ready():                                               # can it answer?
    if "live" not in MODELS:
        raise HTTPException(503, "model not loaded yet")
    return {"version": MODELS["live"][0]}

web = TestClient(app)
print("before start-up:", web.get("/live").status_code, web.get("/ready").status_code)
with TestClient(app) as web:
    print("after start-up: ", web.get("/live").status_code, web.get("/ready").status_code)

from fastapi import BackgroundTasks

@app.post("/predict")
def predict(c: Customer, later: BackgroundTasks) -> Answer:
    version, model = MODELS["live"]
    p = score(model, c)
    later.add_task(lambda: SHADOW.append((p, score(MODELS["shadow"][1], c))))   # after answering
    return Answer(probability=round(p, 3), version=version)

with TestClient(app) as web:
    for i, (age, balance) in enumerate(X[3000:3400]):      # customers no version has studied
        c = {"customer": i, "age": int(age), "balance": float(balance)}
        web.post("/predict", json=c)
old, new = np.array(SHADOW).T
truth = y[3000:3400]
print(f"{len(SHADOW)} requests, average gap {np.abs(old - new).mean():.2f}")
print(f"decisions that would change: {((old > 0.5) != (new > 0.5)).mean():.0%}")
for name, p in (("v1", old), ("v2", new)):
    print(f"right decisions with {name}: {((p > 0.5) == truth).mean():.0%}")

import hashlib

def version_for(customer, share):                          # same customer, same version
    number = int(hashlib.sha256(f"credit:{customer}".encode()).hexdigest()[:8], 16)
    return "v2" if number / 2 ** 32 < share else "v1"

errors = {"v1": 0.002, "v2": 0.03}                         # v2 has a bug nobody has noticed
for share in (0.01, 0.05, 0.25, 1.0):
    calls = [version_for(c, share) for c in range(20_000)]
    failed = sum(rng.random() < errors[v] for v in calls if v == "v2")
    total = calls.count("v2")
    print(f"share {share:4.0%}: {total:4d} customers on v2, "
          f"{failed:3d} errors ({failed / total:.1%})")
    if failed / total > 0.01 and total > 500:
        print("rollback: everyone back to v1")
        break

def waiting(per_second, workers, seconds_each=0.1, n=40_000):
    arrivals = np.cumsum(rng.exponential(1 / per_second, n))   # requests arrive when they want
    free, total = np.zeros(workers), []
    for a in arrivals:
        w = free.argmin()                                  # the first one to be free
        free[w] = max(free[w], a) + rng.exponential(seconds_each)
        total.append(free[w] - a)
    return np.percentile(total, [50, 95, 99])

print("requests/s  busy   median    95%    99%")
for load_ in (5, 15, 25, 28.5):
    p = waiting(load_, workers=3)
    print(f"{load_:10.1f}  {load_ * 0.1 / 3:4.0%}  {p[0]:6.2f} {p[1]:6.2f} {p[2]:6.2f} s")
