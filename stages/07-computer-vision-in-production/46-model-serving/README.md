[Computer Vision Engineer from scratch](../../../README.md) / [Computer vision in production](../README.md)

# Model serving: making a model available to an app

A model saved in a file is of no use to anyone. You build a service that receives requests, rejects wrong ones, tries a new version without risk and goes back in a few seconds.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 145 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/46-model-serving/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/model-serving)

## Why you need it

The model is ready, you saved it in a 7 MB file. But the bank's app is written in another language, runs on other computers and needs an answer while the customer looks at the screen. How can it use that file?

The answer is a **service**: a program that is always on, receives a request ("customer 1, 70 years old, balance 300 euros") and returns an answer ("probability 0.87"). This step is called **model serving**.

Writing the minimum version takes ten lines. The real work is all the rest. What happens if someone sends absurd data? If the new model has a flaw? If a hundred requests arrive together? You recognise a mature service by how it behaves when something goes wrong.

In this lesson you will build a service that:

- checks each request before passing it to the model;
- declares whether it is ready to work;
- tries a new version in secret, then on a few customers;
- goes back to the previous version when errors rise.

## How it works

### First question: do you really need an immediate answer?

![Computing in advance or on request](figures/modes.en.svg)

*In the first case the app reads a table that is already there. In the second it waits for the model.*

- **Batch**: at night you compute the answers for all customers and save them in a table. Simple, cheap, easy to redo.
- **Real time** (or *online*): you compute when the request arrives. You need it if the answer depends on something that just happened, such as a payment to approve.

Choose batch whenever you can. Many real-time services exist only because nobody asked this question.

### How two programs talk

The app and the service communicate with **HTTP**, the same protocol as web pages. The app sends a **request** to an address, for example `/predict`, with the data in **JSON** format (text with names and values). The service answers with more JSON and a **status code**:

| Code | Meaning |
|---|---|
| 200 | All good |
| 422 | The request is badly written: the caller's fault |
| 500 | The service broke: our fault |
| 503 | The service is not ready: try again later |

The set of addresses, required data and answers is the **API**, the contract between the two programs.

### Checking before answering

A model always answers. With age 700 it will give a probability that looks perfectly normal. That is why the check comes **first**.

![A wrong request is stopped](figures/request.en.svg)

*Better an error people notice than a wrong answer they do not.*

### Three ways to change version without damage

The new model passed the exam on old data. With real customers it could go differently. You proceed by degrees.

**1. Shadow**. Each request goes to both versions. The app receives only the old one's answer, the new one's ends up in a log.

![The new version works in the shadow](figures/shadow.en.svg)

*Risk for customers: zero. Cost: twice the calculations.*

**2. Canary**. The new version really answers, but only for 1% of the customers. If it goes well you move to 5%, 25%, everyone. The name comes from the canaries miners took underground: they felt the gas before the men did.

![The gradual release](figures/canary.en.svg)

*The flaw is found when it has touched a few hundred people, not twenty thousand.*

**3. Rollback**. Going back to the previous version. It must be a matter of seconds, rehearsed in advance: that is why the old version stays loaded.

### Why everything slows down at 95% load

If a server takes $s$ seconds per request and $\lambda$ (lambda) arrive per second, with $c$ servers the **utilisation** is

$$
\rho = \frac{\lambda \, s}{c}
$$

$\rho$ (rho) is the part of the time in which the servers are busy. With 25 requests per second, 0.1 seconds each and 3 servers: $25 \cdot 0.1 / 3 \approx 0.83$.

You might think all is well up to 100%. But requests do not arrive at regular intervals: there are waves. With a single server and random arrivals, the average time in the queue is

$$
\text{wait} = s \cdot \frac{\rho}{1 - \rho}
$$

With $\rho = 0.5$ you wait on average as long as another request. With $\rho = 0.95$, nineteen times as long: the denominator gets close to zero.

![Waiting times near the limit](figures/queue.en.svg)

*Up to 75% you hardly notice. Then the red line shoots up.*

The red line is the **p99**, the 99th percentile: 99 requests out of 100 are faster, one is slower. It matters more than the average, because whoever uses the app a hundred times a day meets it every day.

## Build it

### Step 1: one at a time or all together

Two versions of the same model: `v1`, trained on 300 customers, and `v2`, on 3,000. We measure how much it costs to answer one customer at a time compared with all together.

```python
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
```
```text
one customer at a time is more than 50 times slower per customer
```

More than 50 times. Each call has a fixed cost (checks, preparation) that in batch you pay only once. It is another reason to compute in advance when you can. The code does not print the seconds, because they change from one computer to another.

### Step 2: the minimum service

**FastAPI** turns Python functions into web addresses. **Pydantic** checks the data: you describe the shape of a request with a class, and every violation becomes a 422 error. `TestClient` calls the service without needing a network.

```python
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
```
```text
{'probability': 1.0, 'version': 'v1'}
422 [('age', 'Input should be less than or equal to 110')]
422 [('balance', 'Field required'), ('balanse', 'Extra inputs are not permitted')]
```

`Field(ge=16, le=110)` means "greater or equal to 16, less or equal to 110". `extra="forbid"` rejects unknown fields: without it, the typo `balanse` would be silently ignored.

`@app.post("/predict")` is a **decorator**: it registers the function below it as the answer to that address. The answer also contains the version, which we will need shortly.

### Step 3: loading only once

A frequent mistake is reading the model file inside the function that answers.

```python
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
```
```text
the file weighs 7 MB
loading it at every request would at least double the time: True
```

Loading costs more than answering, and this is a tiny model. With one of a few gigabytes each request would take tens of seconds.

### Step 4: on does not mean ready

Loading must be done at start-up, in the `lifespan` function: what comes before `yield` runs once when switching on, what comes after when shutting down. We add two check addresses.

```python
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
```
```text
before start-up: 200 503
after start-up:  200 200
```

`/live` answers the question "is the program alive?", `/ready` answers "can it work?". Before start-up the first gives 200, the second 503. Whoever distributes the requests uses `/ready` so as not to send any to a server that is still loading. If it used only `/live`, at every restart the first customers would get errors.

### Step 5: the new version, in the shadow

`BackgroundTasks` runs a job **after** answering: the customer does not wait for the second model. We send 400 requests from customers neither version has studied.

```python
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
```
```text
400 requests, average gap 0.12
decisions that would change: 11%
right decisions with v1: 83%
right decisions with v2: 80%
```

![The answers of the two versions compared](figures/scatter.en.svg)

*Each dot is a request. In yellow those where the decision would change.*

With `v2` the decision would change for 11% of the customers, about 44. Would it be an improvement? `v1` gets 83% right, `v2` 80%. On 400 cases a three-point difference is within chance, but one thing is clear: **there is no evidence that `v2` is better**, even though it studied ten times as many customers.

Without the shadow test we would have published it with enthusiasm. In reality the right answers often arrive weeks later. The share of different decisions, instead, you know at once.

### Step 6: gradual release and going back

Which customer sees which version? A **hash** of the customer code decides, that is a number computed from the code itself and always equal for the same customer. This way the same person always gets the same version. We simulate a `v2` with a flaw that makes it fail in 3% of the cases.

```python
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
```
```text
share   1%:  193 customers on v2,   6 errors (3.1%)
share   5%:  998 customers on v2,  27 errors (2.7%)
rollback: everyone back to v1
```

At 1% the signs are already there, 6 errors out of 193, but they are few: the rule waits for at least 500 customers before deciding. At 5% it triggers: 27 errors out of 998. The flaw reached a twentieth of the customers, then everyone goes back to `v1` **automatically**, without anyone waking up at night.

### Step 7: how many machines you need

A simulation: requests arriving at random, three servers, 0.1 seconds of work on average.

```python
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
```
```text
requests/s  busy   median    95%    99%
       5.0   17%    0.07   0.30   0.46 s
      15.0   50%    0.09   0.33   0.49 s
      25.0   83%    0.19   0.68   1.07 s
      28.5   95%    0.59   3.39   4.26 s
```

From 15 to 25 requests per second the p99 doubles. From 25 to 28.5, just 14% more traffic, it **quadruples** and goes beyond 4 seconds. The work to do is the same: it is the queues.

Rule of thumb: size the service to stay around 60-70% at peak time.

Run it: `python learn.py run 46`.

## In production

### Which format to save the model in

| Format | Strengths | Watch out |
|---|---|---|
| `joblib`, `pickle` | One line of code | Opening the file **runs code**: never files from strangers. It needs the same library versions |
| `skops` | Similar, but you can inspect the contents before loading | Supports fewer types of objects |
| ONNX | Works without Python too, usually with little memory | Not all models can be converted |

### From script to service

The file `app.py` is started with a web server and packed into a **container**, a box with the program and the libraries in the right versions inside:

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py model.joblib ./
USER nobody
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

`--workers 2` starts two processes, and each loads its own copy of the model: memory doubles.

### Using a ready-made service

**SageMaker**, **Vertex AI** and **Azure Machine Learning** host the model for you. On SageMaker you find what you built here under other names: real-time endpoints, batch jobs, shadow variants and traffic splitting. It pays off when you have many models or peaks that are hard to predict. For a single model, a container is often simpler and costs less.

### If the model receives photos

You do not send a photo inside a JSON: you upload it as a file. With FastAPI, after installing `python-multipart` too:

```python
import io

from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

app = FastAPI()
Image.MAX_IMAGE_PIXELS = 40_000_000                              # stops files made to fill the memory

@app.post("/photo")
def photo(file: UploadFile):
    data = file.file.read(10_000_001)
    if len(data) > 10_000_000:
        raise HTTPException(413, "photo larger than 10 MB")
    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image).convert("RGB")    # phones save the rotation apart
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(422, "this file is not a readable photo")
    return {"width": image.width, "height": image.height}        # here goes the model
```

Three things to remember: put a limit on the size, straighten phone photos, and use the same resizing as in training. If the model runs on a GPU, collect the requests that arrive within the same 10 milliseconds and process them together: it is called **dynamic batching**, and it often multiplies the photos per second.

### What to keep an eye on

| What | Alarm when |
|---|---|
| Share of 500 errors | It exceeds 1% for five minutes |
| p95 and p99 | They exceed the limit agreed with those who use the service |
| Share of 422 | It jumps: someone changed the format |
| Distribution of the answers | The average moves: the topic of the lesson on drift |

For each request save time, version, data received and answer. It will help you answer complaints, find out when incoming data differ from the training data and create data for the next training run. Be careful with personal data: keep only what is needed, and for a set time.

### A plan B

If the model does not answer, what does the app do? Decide it beforehand: a simple rule ("above 1,000 euros a person checks"), the last saved answer, or an honest message. Also set a **timeout**, the longest time to wait. A slow service can block everything that depends on it.

## Where it breaks

**The service corrects the data by itself.** Missing age? It puts 40. It works for months, then you find out that half of the requests arrived without an age. Reject, or at least count how often it happens.

**The data preparation is rewritten in the service.** One copy of the formula in training, another one here. Sooner or later they become different, and the model gets worse without any error in the logs. It is called **training-serving skew**. The remedy is to use the same code in both places, and every now and then compare the answers on the same examples.

**A rollback never tried.** You try it for the first time during a failure and find out the old version was deleted. Try it every month, when all is well.

**A canary chosen at random at each request.** The same customer sees two different prices by refreshing the page. Use the hash of the customer code.

**You only look at the average time.** 80 milliseconds on average can hide one customer in a hundred who waits five seconds. Always look at the p99 too.

**The shadow slows down the one that answers.** If the second model runs before the answer, or uses the same machine that is already full, customers notice. Run it afterwards, and if the load is high only on part of the requests.

## Key terms

| Term | What it means |
|---|---|
| Model serving | Making a model usable by other programs |
| Batch | Computing all the answers in advance |
| Real time (online) | Computing the answer when the request arrives |
| API | The contract that says how to ask and what you receive |
| Status code | The number that says how it went: 200, 422, 500, 503 |
| Readiness | The check that says whether the service is ready to work |
| Shadow | The new version works, but nobody sees its answers |
| Canary | The new version answers a few customers, then more and more |
| Rollback | Going back to the previous version |
| p99 | The time within which 99 answers out of 100 arrive |
| Timeout | The longest time after which you stop waiting |

## Exercise: Swap models without dropping a request

The `ModelSlot` class holds the live model and lets you change it while requests arrive from several threads.

- **`predict`** answers with the prediction and the version name, which must come from the **same** model even if someone is replacing it right now. *Hint: keep version and model in a single tuple and read it only once.*
- **`deploy`** tries the new model on a few examples with a range of acceptable values. It goes live only if it passes them all; otherwise it returns the list of problems and the old one stays in place. A model that raises an error is a problem to report, not a crash.
- **`rollback`** goes back to the previous version, one step only. If there is none, it raises a `RuntimeError`.
- **`set_shadow`** puts beside it a model that sees the real requests without answering the users. The pairs of predictions end up in `shadow_log`. If the shadow model breaks, the user must not notice: the log gets `None`.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 46
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** 40 requests per second arrive, each takes 0.05 seconds. How many servers do you need to stay below 70%? *Hint: $40 \cdot 0.05 = 2$ servers always busy; $2 / 0.7 \approx 2.9$.*
2. **One more field.** Add to `Customer` an optional field `country`, which accepts only "IT", "FR" and "DE". *Hint: `Literal["IT", "FR", "DE"] | None = None`, from the `typing` module.*
3. **A complete log.** Make each request save version, probability and time taken, then print the p99. *Hint: `time.perf_counter()` at the start and at the end of `predict`.*
4. **A shadow that breaks.** Make `v2` raise an error one time in ten. Does the service keep answering? Count its errors. *Hint: put the call in a `try`/`except` inside the function that runs afterwards.*

**Done when** you start the service on your computer, call it from the browser at `/docs`, change version while it receives requests and go back, without a single request failing.

## Check your understanding

**1. You have to send one email a month to customers at risk. How do you use the model?**

- **A.** With an always-on service that answers in milliseconds
- **B.** In batch: one night a month you compute everything and save a table
- **C.** In the phone app

<details>
<summary>Answer</summary>

**B.** Nobody is waiting for the answer. Batch costs less, is simpler and if it breaks you have time to fix it.

</details>

**2. A request arrives with age 700. What should the service do?**

- **A.** Answer with an error that says which field is wrong
- **B.** Give a probability anyway
- **C.** Replace 700 with 70

<details>
<summary>Answer</summary>

**A.** The model would give a believable, wrong number. A clear error lets the caller discover the problem.

</details>

**3. What is shadow mode for?**

- **A.** To hide the model from hackers
- **B.** To use less memory
- **C.** To have the new version work on real requests, without anyone seeing its answers

<details>
<summary>Answer</summary>

**C.** You find errors, slowness and different decisions before a single customer is affected.

</details>

**4. Three servers are 95% busy. What happens to response times?**

- **A.** They stay the same until 100%
- **B.** They get much longer, especially for the unluckiest
- **C.** They get shorter, because the servers are warm

<details>
<summary>Answer</summary>

**B.** Requests arrive in waves. With no margin, each wave forms a queue that takes long to clear.

</details>

**5. Why does every answer contain the version number of the model?**

- **A.** To trace which model decided, when someone complains or something goes wrong
- **B.** For looks
- **C.** Because Python requires it

<details>
<summary>Answer</summary>

**A.** During a release two versions live together. Without a label you cannot tell which one gave the wrong answer.

</details>

## Go deeper

- [FastAPI: Tutorial](https://fastapi.tiangolo.com/tutorial/)
- [scikit-learn: Model persistence](https://scikit-learn.org/stable/model_persistence.html)
- [AWS: Shadow tests in SageMaker AI](https://docs.aws.amazon.com/sagemaker/latest/dg/shadow-tests.html)

---

[← 45. Live video: from cameras to alerts](../45-video-pipelines/README.md) &nbsp;·&nbsp; [47. Training pipelines: from a notebook to a reliable process →](../../08-mlops-making-the-system-last/47-ml-pipelines/README.md)
