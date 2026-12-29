[Computer Vision Engineer from scratch](../../../README.md) / [MLOps: making the system last](../README.md)

# Cloud basics: permissions, networks, secrets and costs

Before putting anything online you must know who can touch it, who can reach it and what it costs when nobody uses it. You build miniature versions of the permission check, a firewall, expiring links and a bill with real prices.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 130 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/51-cloud-basics/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/cloud-basics)

## Why you need it

Marta wants to try something quick on the cloud. She creates an access key with every permission, pastes it into the code and saves the project on GitHub, in a public repository. She goes to bed.

There are programs that read GitHub all the time, looking for exactly that. The next morning her account has dozens of machines with GPUs, switched on in countries Marta has never been to. They work for someone else, and the bill comes to her.

Marta did not make a programming mistake. She was missing four answers, which no Docker tutorial gives you:

- **who can do what?** That key could do everything, while Marta needed to read one file;
- **who can get there?** Something switched on in the cloud can be reachable by the whole world, or by nobody;
- **where do the keys live?** Certainly not in the code;
- **how much am I spending?** The meter runs while you sleep too.

In this lesson you answer all four, and build in Python a miniature version of each mechanism. We will use the names of **AWS**, Amazon's cloud. Those of Azure and Google Cloud are in a table: the words change, the ideas remain.

Knowing what an API and a container are, from the previous lessons, is enough. You do not need an account: all the code runs on your PC.

## How it works

### Other people's computers, in other people's buildings

The **cloud** is a set of computers that belong to a company and that you rent, often by the second. Your space inside it is called an **account**: it has an owner, a bill and a wall separating it from other customers' accounts.

The computers sit in real buildings, organised on two levels:

- a **region** is a place, for example Frankfurt, Dublin or Milan;
- an **availability zone** is a group of buildings within that region, with its own power and network.

![One region, three groups of buildings](figures/region.en.svg)

*If zone A loses power, the app keeps working in B.*

You choose the region for three reasons: where the data must stay, how close it is to customers, which services it offers. The AI ones are not everywhere.

Zones are there so as not to fall all together. If a zone is down with probability $p$, and faults do not depend on each other, the probability that two are down at the same moment is

$$
P(\text{both down}) = p \cdot p = p^2
$$

With $p = 0.001$ a zone is down about 44 minutes a month. Two together, less than 3 seconds. In reality it goes a little worse, because some faults hit the whole region, but the gain remains huge.

### The same service, three names

Every cloud has hundreds of services. An AI app needs only a few, and each one answers a question:

| The question | AWS | Azure | Google Cloud |
|---|---|---|---|
| Who can do what? | IAM | Entra ID and Azure RBAC | IAM |
| Who is this program? | IAM role | managed identity | service account |
| Who can get there? | VPC | Virtual Network | VPC |
| Where do I put files? | S3 | Blob Storage | Cloud Storage |
| Who runs Postgres? | RDS | Azure Database | Cloud SQL |
| Where do passwords live? | Secrets Manager | Key Vault | Secret Manager |
| What happened? | CloudWatch | Azure Monitor | Cloud Logging |
| What am I spending? | Budgets | Cost Management | Cloud Billing |

There is also a division of duties, which AWS calls *shared responsibility*. The cloud answers for buildings, machines and disks. **You answer for how you configure them**: if you leave an archive open to everybody, as far as the cloud is concerned it is working perfectly.

### The bouncer with the list

**IAM** (*Identity and Access Management*) is the service that decides who can do what. Every request to AWS goes through it, no exceptions. It contains three kinds of object:

- a **user** is a person, or a key representing one;
- a **role** is an identity a program wears while it works, like a uniform;
- a **policy** is the list of rules attached to either of them.

A rule is a small piece of JSON with three entries:

| Entry | What it says | Example |
|---|---|---|
| `Effect` | allow or forbid | `Allow` |
| `Action` | the operation | `s3:GetObject`, that is reading a file |
| `Resource` | on what | `arn:aws:s3:::shop-docs/*` |

The last one is an **ARN**, the full address of a thing inside AWS. This one means "all the files in the container `shop-docs`": the asterisk stands for any text.

To decide, IAM always follows the same order:

![How AWS decides whether to let you through](figures/decision.en.svg)

*A ban wins over everything. Silence means no.*

As a formula, calling $V$ the set of rules forbidding this request and $P$ the set of rules allowing it:

$$
\text{goes through} \iff V = \varnothing \;\text{ and }\; P \neq \varnothing
$$

The symbol $\varnothing$ means an empty set. So: nobody forbids, and at least one allows.

The principle to follow is called **least privilege**: give only the permissions needed to do the job. It is not distrust of your code. It is that one day someone might fool it, for example with a prompt injection, that is a text written on purpose to make it do something else, and at that moment they can do everything it can do.

![What an intruder could do in our app's place](figures/radius.en.svg)

*With all three policies the app works. That is why the mistake goes unnoticed.*

### A key that expires on its own

There are two ways of proving who you are. A **permanent key** is a string that is valid until someone cancels it. A **role** instead receives temporary credentials, which last a few hours and renew themselves.

![How long is a stolen key worth?](figures/keys.en.svg)

*The permanent key is good until you notice. The temporary one expires anyway.*

If credentials last $T$ hours and are stolen at any moment, the thief has on average half of that left:

$$
\text{useful time} \approx \frac{T}{2}
$$

With $T = 6$ hours that is 3 hours. With a permanent key it is the days, or months, that pass before somebody notices. What is more, a role cannot be published by mistake, because **nothing is written in the code**.

### Who may knock

Your private network in the cloud is called a **VPC** (*Virtual Private Cloud*). It is a space of addresses that cannot be seen from outside. You divide it into **subnets**, like a building into floors:

- a **public** subnet has a road to the internet;
- a **private** subnet does not: you cannot get there from outside.

The size is written with a slash, for example `10.0.1.0/24`. An address is made of 32 bits, and the number after the slash says how many are fixed:

$$
\text{addresses} = 2^{32 - n} \qquad\text{with } n = 24: \quad 2^8 = 256
$$

To each piece you then attach a **security group**, that is the list of who may knock and at which **port**. The port is a number that tells apart the services on the same machine: 443 for HTTPS, 5432 for Postgres.

![From the street to the database there is no direct way](figures/network.en.svg)

*Each one accepts only whoever stands in front of it.*

The **load balancer** is the only piece everybody can reach. It receives the requests and spreads them among the copies of the API.

One problem remains: how does a piece in a private subnet get *out*, for example to call an outside service? You use a **NAT gateway**, a door that opens only from the inside. Remember the name: you will find it again on the bill.

### Files, database and safe

**Files** go into S3, an object store. A **bucket** is a container, and each file in it has a name, such as `invoices/anna.pdf`. Folders do not exist: that slash is part of the name. New buckets are private, and must stay so. To let a customer download a file you give them a **signed link**, valid for a few minutes.

**The database** is better taken managed. The cloud looks after updates, backups and the standby copy; you are left with tables, queries and permissions.

**Passwords** live in a secret store. The app asks for them when it needs them, and IAM decides whether to hand them over. There is an extra advantage: they can be changed often, and automatically. That is **rotation**. Provided the app notices, as you will see in step 5.

### The meter is always running

A cloud bill is a sum of two parts:

$$
\text{bill} = \underbrace{\sum_i \text{price}_i \cdot \text{hours}_i}_{\text{what is switched on}} + \underbrace{\sum_j \text{price}_j \cdot \text{quantity}_j}_{\text{what you use}}
$$

The symbol $\sum$ means "sum of all the items". People usually think of the second part: requests, tokens, gigabytes. The surprises come from the first, which you pay even with zero users. A month has about 730 hours, so 5 cents an hour becomes 36 dollars.

![A month with no users at all](figures/bill.en.svg)

*Official Frankfurt prices, December 2026, without the model and without taxes.*

## Build it

We will use only Python's standard library. The example is the assistant of a lamp shop, which answers by reading the shop's documents. With a model that predicts sales the names of the folders would change, not the mechanisms.

### Step 1: the bouncer

`fnmatchcase` compares a text with a pattern that may contain asterisks. `decide` looks for all the rules concerning the request, then applies the order seen above.

```python
from fnmatch import fnmatchcase

def decide(rules, action, resource):
    """A 'no' wins over everything; then a 'yes' is needed; if nobody spoke, it is no."""
    effects = [r["Effect"] for r in rules
               if any(fnmatchcase(action, a) for a in r["Action"])
               and any(fnmatchcase(resource, x) for x in r["Resource"])]
    if "Deny" in effects: return "no, a rule forbids it"
    return "yes" if "Allow" in effects else "no, nobody allowed it"

minimal = [
    {"Effect": "Allow", "Action": ["s3:GetObject"], "Resource": ["arn:aws:s3:::shop-docs/*"]},
    {"Effect": "Deny", "Action": ["s3:*"], "Resource": ["arn:aws:s3:::shop-docs/drafts/*"]},
    {"Effect": "Allow", "Action": ["bedrock:InvokeModel*"], "Resource": ["arn:aws:bedrock:*"]},
]
docs = "arn:aws:s3:::shop-docs"
for action, resource in [("s3:GetObject", f"{docs}/returns.md"),
                         ("s3:GetObject", f"{docs}/drafts/prices-2027.md"),
                         ("s3:DeleteObject", f"{docs}/returns.md")]:
    print(f"{action:16s} {resource[13:]:32s} {decide(minimal, action, resource)}")
```
```text
s3:GetObject     shop-docs/returns.md             yes
s3:GetObject     shop-docs/drafts/prices-2027.md  no, a rule forbids it
s3:DeleteObject  shop-docs/returns.md             no, nobody allowed it
```

Three requests, three different answers. The second is explicitly forbidden, even though the first rule would allow the whole bucket. The third is forbidden by nobody: simply nobody allowed it, and that is enough.

The difference matters when something does not work. In the second case you must remove a ban, in the third add a permission.

### Step 2: how much damage can it do?

Suppose an intruder takes control of the app. Let us try the same eight operations with three different policies.

```python
operations = {                                   # what someone could try with our identity
    "read the documents": ("s3:GetObject", f"{docs}/returns.md"),
    "call the model": ("bedrock:InvokeModel", "arn:aws:bedrock:eu:model"),
    "read the payroll": ("s3:GetObject", "arn:aws:s3:::shop-payroll/december.csv"),
    "delete documents": ("s3:DeleteObject", f"{docs}/returns.md"),
    "delete backups": ("s3:DeleteBucket", "arn:aws:s3:::shop-backup"),
    "delete the database": ("rds:DeleteDBInstance", "arn:aws:rds:eu:db/shop"),
    "switch on GPUs": ("ec2:RunInstances", "arn:aws:ec2:eu:gpu"),
    "create a new user": ("iam:CreateUser", "arn:aws:iam:::user/intruder"),
}
needed = {"read the documents", "call the model"}     # the only two our app really uses
policies = {
    "everything": [{"Effect": "Allow", "Action": ["*"], "Resource": ["*"]}],
    "all of s3": [{"Effect": "Allow", "Action": ["s3:*", "bedrock:*"], "Resource": ["*"]}],
    "minimal": minimal,
}

def reach(rules): return {name for name, o in operations.items() if decide(rules, *o) == "yes"}

for name, rules in policies.items():
    can = reach(rules)
    print(f"{name:11s} the app works: {needed <= can}   more than it needs: {len(can - needed)}")
    if can - needed: print("   ", ", ".join(sorted(can - needed)))
```
```text
everything  the app works: True   more than it needs: 6
    create a new user, delete backups, delete documents, delete the database, read the payroll, switch on GPUs
all of s3   the app works: True   more than it needs: 3
    delete backups, delete documents, read the payroll
minimal     the app works: True   more than it needs: 0
```

The `the app works` column always says `True`. That is the trap: with a policy that is too wide you see no error, so nobody goes back to tighten it. `s3:*` looks like a reasonable permission, "just the files", and yet it includes payroll and backups.

The practical way to reach the minimal policy is to start from zero, read the error and add one line at a time.

### Step 3: who gets how far

`doors` is the list of security groups. Each piece says who it accepts: an address, written with the slash, or the name of another piece. `0.0.0.0/0` has zero fixed bits, so it means "the whole internet".

```python
from ipaddress import ip_address, ip_network

for name, block in {"public": "10.0.0.0/24", "private": "10.0.1.0/24"}.items():
    size = ip_network(block).num_addresses       # AWS keeps 5 addresses in each subnet
    print(f"{name:8s}{block}: {size} addresses, {size - 5} for you")

doors = {                                        # who may knock, and on which port
    "balancer": [("0.0.0.0/0", 443)],
    "api": [("balancer", 8000)],
    "database": [("api", 5432)],
}

def opens(doors, visitor, target, port):
    """visitor: the name of one of our pieces, or an address on the internet."""
    for allowed, p in doors[target]:
        if p == port and allowed == visitor: return True
        if p == port and "/" in allowed and visitor[0].isdigit():
            if ip_address(visitor) in ip_network(allowed): return True
    return False

stranger = "203.0.113.7"
for visitor, target, port in [(stranger, "balancer", 443), (stranger, "api", 8000),
                              ("api", "database", 5432), (stranger, "database", 5432)]:
    print(f"{visitor:12s}-> {target:9s}{port:5d} {opens(doors, visitor, target, port)}")

doors["database"].append(("0.0.0.0/0", 5432))    # "just for five minutes, to try something"
print("open to the world:", [(name, port) for name, rules in doors.items()
                             for allowed, port in rules if allowed == "0.0.0.0/0"])
```
```text
public  10.0.0.0/24: 256 addresses, 251 for you
private 10.0.1.0/24: 256 addresses, 251 for you
203.0.113.7 -> balancer   443 True
203.0.113.7 -> api       8000 False
api         -> database  5432 True
203.0.113.7 -> database  5432 False
open to the world: [('balancer', 443), ('database', 5432)]
```

A stranger reaches the balancer and stops there. Only the API gets through to the database.

The last lines show the most common mistake: someone opens the database "for five minutes", to connect from home, and then forgets. The final check finds two doors open to the world. The balancer's 443 is intended, the other is not. It is worth running every day.

### Step 4: a link that expires

A customer must download their invoice, but the bucket is private. The server writes in the link when it expires, and adds a **signature**: a code computed from the text and from a key only it knows. `hmac` is the standard function for doing this.

```python
import hashlib, hmac

KEY = b"known only to our server"

def signature(path, expires):
    message = f"{path}|{expires}".encode()
    return hmac.new(KEY, message, hashlib.sha256).hexdigest()[:12]

def make_link(path, now, seconds):
    return f"{path}?expires={now + seconds}&signature={signature(path, now + seconds)}"

def open_link(link, now):
    path, query = link.split("?")
    values = dict(pair.split("=") for pair in query.split("&"))
    if not hmac.compare_digest(values["signature"], signature(path, values["expires"])):
        return "refused: the signature does not match"
    return f"here is {path}" if now < int(values["expires"]) else "refused: expired"

link = make_link("invoices/anna.pdf", now=1000, seconds=300)
print(link)
print("after 1 minute :", open_link(link, 1060))
print("after 6 minutes:", open_link(link, 1360))
print("another invoice:", open_link(link.replace("anna", "marco"), 1060))
print("longer expiry  :", open_link(link.replace("1300", "9999"), 1360))
```
```text
invoices/anna.pdf?expires=1300&signature=09c95d0a717d
after 1 minute : here is invoices/anna.pdf
after 6 minutes: refused: expired
another invoice: refused: the signature does not match
longer expiry  : refused: the signature does not match
```

The customer can read everything in the link, including the expiry. But if they change one letter the signature no longer adds up, and to compute the right one they need the key. So Anna cannot open Marco's invoice, nor give herself more time.

`compare_digest` compares the two signatures always taking the same time. A normal `==` stops at the first different letter, and by measuring that time the signature can be guessed one piece at a time.

Note the limit: whoever has the link gets in. If Anna forwards it, for five minutes it works for others too.

### Step 5: the password that changes

At minute 60 the database password changes. Let us count for how many minutes, in a day, the app is refused.

```python
class Vault:
    """The password changes at minute 60; the old one still works for `overlap` minutes."""
    def __init__(self, overlap): self.overlap = overlap
    def read(self, minute): return "old" if minute < 60 else "new"
    def works(self, password, minute):
        return password == self.read(minute) or (password == "old" and minute < 60 + self.overlap)

def failures(overlap, reread_every):
    """Minutes, out of 24 hours, in which the app is refused by the database."""
    vault, password, failed = Vault(overlap), None, 0
    for minute in range(24 * 60):
        if minute == 0 or (reread_every and (minute - 7) % reread_every == 0):
            password = vault.read(minute)
        failed += not vault.works(password, minute)
    return failed

for name, overlap, every in [("read once at the start", 0, None),
                             ("read again every 15 minutes", 0, 15),
                             ("same, and two passwords valid", 30, 15)]:
    print(f"{name:30s} minutes with errors: {failures(overlap, every)}")
```
```text
read once at the start         minutes with errors: 1380
read again every 15 minutes    minutes with errors: 7
same, and two passwords valid  minutes with errors: 0
```

Reading the password only once is the most natural way of writing the code, and it costs 23 hours of outage. Reading it again every 15 minutes reduces everything to 7 minutes. If both passwords are valid for a while, the errors disappear.

When you cannot have two valid passwords there is another way: if the database refuses, read the secret again and retry once.

### Step 6: the bill of an empty month

A small app with half a **vCPU** (a slice of processor) and 1 GB of memory, a load balancer, a small database with 20 GB of disk. The prices are those of the AWS price list for Frankfurt, in December 2026.

```python
HOURS = 730                                      # hours in an average month
PRICE = {"vcpu": 0.04656, "gb": 0.00511, "balancer": 0.027, "address": 0.005, "nat": 0.052,
         "database": 0.019, "disk": 0.137, "secret": 0.40}      # dollars, Frankfurt, December 2026

def standing_bill(copies=1, nat=0):
    """What a small app costs in a month in which nobody uses it."""
    return {
        "containers": HOURS * copies * (0.5 * PRICE["vcpu"] + 1 * PRICE["gb"]),
        "load balancer": HOURS * PRICE["balancer"],
        "public addresses": HOURS * PRICE["address"] * (2 + (nat or copies)),
        "database": HOURS * PRICE["database"] + 20 * PRICE["disk"],
        "secret": PRICE["secret"],
        "NAT gateways": HOURS * PRICE["nat"] * nat,
    }

for name, bill in (("simple", standing_bill()), ("with two NAT gateways", standing_bill(nat=2))):
    print(f"{name}: {sum(bill.values()):.0f} dollars a month")
    print("   ", ", ".join(f"{item} {cost:.1f}" for item, cost in bill.items() if cost))
```
```text
simple: 68 dollars a month
    containers 20.7, load balancer 19.7, public addresses 10.9, database 16.6, secret 0.4
with two NAT gateways: 148 dollars a month
    containers 20.7, load balancer 19.7, public addresses 14.6, database 16.6, secret 0.4, NAT gateways 75.9
```

That is 68 dollars a month without having served anybody. The container, that is your app, is less than a third.

Then there is the second line. Many guides advise putting the API in a private subnet, with a NAT gateway in each zone. It is good advice for security, but hardly any of them say that it **more than doubles the bill** of a small project. It is worth it when you handle sensitive data, or when your company's rules require it.

### Step 7: noticing in time

An app costs 3.50 dollars a day. From day 8 someone forgets a test machine, switched on at 8.50. The budget is 150. Let us compare two alarms: "you have already spent 80%" and "at this rate you will go over". The second uses a proportion:

$$
\text{forecast} = \frac{\text{spent so far}}{\text{days passed}} \cdot 30
$$

```python
def first_days(daily, budget, days=30):
    """First day of the 'you have spent 80%' alarm and of the 'you are going to exceed' one."""
    spent, by_spend, by_forecast = 0, None, None
    for day, cost in enumerate(daily, start=1):
        spent += cost
        if by_spend is None and spent >= 0.8 * budget: by_spend = day
        if by_forecast is None and day >= 5 and spent / day * days > budget: by_forecast = day
    return by_spend, by_forecast, spent

# from day 8 a test machine is left on: 8.50 dollars a day that nobody notices
daily = [3.50 if day < 8 else 3.50 + 8.50 for day in range(1, 31)]
by_spend, by_forecast, total = first_days(daily, budget=150)
print(f"end of the month without looking: {total:.0f} dollars, with a budget of 150")
print(f"alarm on 80% spent: day {by_spend}    alarm on the forecast: day {by_forecast}")
saved = sum(daily[:by_forecast]) + 3.50 * (30 - by_forecast)
print(f"switched off on day {by_forecast}: {saved:.0f} dollars at the end of the month")
```
```text
end of the month without looking: 300 dollars, with a budget of 150
alarm on 80% spent: day 15    alarm on the forecast: day 9
switched off on day 9: 122 dollars at the end of the month
```

![The same forgotten machine, two alarms](figures/budget.en.svg)

*The alarm on the forecast looks at where you are heading, not at where you are.*

The forecast warns on day 9, one day after the mistake. The other alarm waits until day 15. Switching off at once, the month costs 122 dollars instead of 300. You set both: the forecast finds slow leaks, the threshold on spending confirms the big ones.

Run it: `python learn.py run 51`.

## In production

### The first evening with a real account

Before creating anything, in this order:

1. **Protect the owner.** The user you opened the account with is called *root* and can do everything. Turn on the second factor, do not create access keys for it and then stop using it.
2. **Set a budget**, with the two alarms of step 7.
3. **Choose a region** and stay there. Things forgotten in other regions do not appear on the page you usually look at.
4. **Log in from the terminal without permanent keys.**

In December 2026 a new account receives 100 dollars of credit, and another 100 by completing some activities. Once the credits, or the six months of the free plan, are over, you pay.

```bash
aws login                                 # opens the browser: temporary credentials (AWS CLI 2.32+)
aws configure set region eu-central-1     # Frankfurt
aws sts get-caller-identity               # who am I, in which account?
```

The last command answers the question "with which identity am I working?". Run it before every important operation: the classic disaster is believing you are in the test account.

### Bucket, permissions and budget with Terraform

Terraform describes in a file what must exist, and creates it for you. It compares the file with what already exists and changes only the difference. Inside you recognise today's pieces:

```hcl
resource "aws_s3_bucket" "docs" {
  bucket = "example-shop-docs"                  # the name must be unique in the whole of AWS
}

resource "aws_s3_bucket_public_access_block" "docs" {
  bucket                  = aws_s3_bucket.docs.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

data "aws_iam_policy_document" "app" {
  statement {                                   # the first rule of step 1
    effect    = "Allow"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.docs.arn}/*"]
  }
}

resource "aws_budgets_budget" "month" {
  name         = "whole-account"
  budget_type  = "COST"
  limit_amount = "150"
  limit_unit   = "USD"
  time_unit    = "MONTHLY"
  notification {                                # the alarm on the forecast, step 7
    notification_type          = "FORECASTED"
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    subscriber_email_addresses = ["you@example.com"]
  }
}
```

Mind the timing: **an ordinary budget is updated up to three times a day**. If a program goes mad and calls the model a thousand times a minute, the email arrives hours later. That is why the real limits are in your app: maximum number of copies, a cap per customer, a token quota. For Bedrock AWS also offers budgets dedicated to AI, updated within minutes. They can block the calls, but only if you create them from the account that manages an organization.

### Signed links and secrets from Python

With `boto3`, AWS's library for Python, steps 4 and 5 become:

```python
import json, time
import boto3

s3 = boto3.client("s3", region_name="eu-central-1")        # no keys: it uses the role
link = s3.generate_presigned_url(
    "get_object", Params={"Bucket": "example-shop-invoices", "Key": "anna.pdf"}, ExpiresIn=300)

secrets, cache = boto3.client("secretsmanager", region_name="eu-central-1"), {}

def secret(name, max_age=900):
    """Reads the secret again every 15 minutes, so that rotation does not catch us out."""
    value, when = cache.get(name, (None, 0))
    if time.time() - when > max_age:
        value = json.loads(secrets.get_secret_value(SecretId=name)["SecretString"])
        cache[name] = (value, time.time())
    return value
```

A detail that wastes whole afternoons: a signed link cannot live longer than the credentials that created it. If you ask for 7 days but your identity is a role, the link dies when the role's session expires.

### What to look at when something is wrong

| What you see | It is usually |
|---|---|
| error 403, `AccessDenied` | a permission: read in the message which action and which resource |
| the connection hangs until the timeout | the network: a rule missing in the security group, or no way out |
| `ExpiredToken` | temporary credentials have expired: log in again |
| error 429 or `ThrottlingException` | you have exceeded a quota |
| it works on the PC but not in the container | on the PC you use **your** identity, in the container the role's |

The first two rows are the most useful. **An immediate refusal is a permission, a long silence is the network.**

Logs stay in CloudWatch forever, unless you say otherwise, and you pay for them. Set an expiry, for example 30 days. And remember: neither passwords nor personal data must end up in the logs.

## Where it breaks

- **`"Action": "*"` to make the demo work.** It works, and will stay there for years. Start narrow and widen by reading the errors.
- **Permanent keys in the code, or in a `.env` file that ended up on GitHub.** Use roles. If it has already happened, cancel the key at once: deleting the file is not enough, it stays in the history.
- **The database open to `0.0.0.0/0`.** It is found within hours by programs trying addresses at random.
- **A public bucket for convenience.** A signed link solves the same problem.
- **The password read only at start-up.** All fine until the first rotation, usually at night.
- **A policy on the bucket and not on the files.** `shop-docs` and `shop-docs/*` are two different resources: listing the files concerns the first, reading them the second.
- **Believing that switched off means free.** Disks, reserved addresses and backups keep costing even without the machine.
- **Working as root.** A typing error meets no ban.

## Key terms

| Term | Meaning |
|---|---|
| **Account** | Your space in the cloud, with an owner and a bill. |
| **Region** | The place where the computers are, for example Frankfurt. |
| **Availability zone** | An independent group of buildings inside a region. |
| **IAM** | The service that decides who can do what. |
| **Policy** | A list of rules allowing or forbidding operations. |
| **Role** | The identity of a program, with credentials that expire on their own. |
| **ARN** | The full address of a resource in AWS. |
| **Least privilege** | Giving only the permissions that are needed. |
| **VPC and subnet** | Your private network, and the parts you divide it into. |
| **Security group** | The list of who may connect, and to which port. |
| **NAT gateway** | The way out to the internet for whatever sits in a private subnet. |
| **Bucket** | A container of files in S3. |
| **Signed link** | An address that opens a private file for a short time. |
| **Rotation** | Changing a password at regular intervals, automatically. |

## Exercise: Permissions, doors, links and alarms

Four checks the cloud does for you, and that you now write yourself.

- **`decide`** applies IAM's rules. A ban always wins, and if nobody allowed the request the answer is no. *Hint: collect the effects of all the rules that match, then look at what is inside.*
- **`reachable`** finds all the pieces you can get to from a starting point, step by step. *Hint: keep a list of pieces to visit and a set of those already seen, otherwise a closed loop never ends.*
- **`open_link`** checks a signed link. Look at the signature first and only then at the expiry, with `hmac.compare_digest`.
- **`first_alarm`** says on which day the forecast for the month goes over the budget. In the first days it gives no opinion.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 51
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Warm-up.** How many addresses does a `/26` subnet have, and how many can you use on AWS? What does a service at 0.012 dollars an hour cost in a month, if present in two zones? *Hint: 2 to the power of the bits left free, and 730 hours.*
2. **The missing permission.** Write `explain(rules, action, resource)`, which besides the answer returns the rule that decided. If no rule allowed the request, propose the one to add, as narrow as possible.
3. **How far it gets.** The intruder now controls the API. Using `doors`, write a function that lists all the pieces reachable from a starting point, step by step. Then add a test machine that accepts everybody on port 22 and that the database accepts: what changes? *Hint: it is a graph traversal, set aside the pieces already seen.*
4. **Your bill.** With the prices of step 6 compute the fixed cost of the project you want to put online. Then remove one item at a time and write down what you lose.

**Done when** you can say, for your app: which permissions it needs, who can reach each piece, where the passwords live and what a month without users costs.

## Check your understanding

**1. One rule allows reading the whole bucket, another forbids the `drafts` folder. Can you read a file in `drafts`?**

- **A.** Yes, because at least one rule allows it
- **B.** No, a ban always wins
- **C.** It depends on which rule was written first

<details>
<summary>Answer</summary>

**B.** The order does not matter. If even one rule forbids, the answer is no.

</details>

**2. Your API runs on AWS and must read a file. How do you give it permission?**

- **A.** You assign it a role
- **B.** You put an access key in the code
- **C.** You make the file public

<details>
<summary>Answer</summary>

**A.** With a role the credentials arrive on their own, last a few hours and you write them nowhere.

</details>

**3. Which rule is almost always a mistake?**

- **A.** The balancer accepts everybody on port 443
- **B.** The API accepts only the balancer on 8000
- **C.** The database accepts everybody on 5432

<details>
<summary>Answer</summary>

**C.** Only those who need it should reach the database, that is the API.

</details>

**4. The database password changes every week and the app reads it only at start-up. What happens?**

- **A.** Nothing, the cloud tells the app
- **B.** It works until the change, then the database refuses it
- **C.** The old password is valid forever

<details>
<summary>Answer</summary>

**B.** It must be read again from time to time, or after a refusal.

</details>

**5. Your app has no users yet. What do you spend?**

- **A.** Zero, you pay only for what you use
- **B.** Only the cost of the model
- **C.** The price of everything that is switched on, such as database and balancer

<details>
<summary>Answer</summary>

**C.** Many pieces are paid by the hour, even if nobody touches them.

</details>

## Go deeper

- [AWS: Policy evaluation logic](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_evaluation-logic.html)
- [AWS: Security best practices in IAM](https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html)
- [AWS: Security groups](https://docs.aws.amazon.com/vpc/latest/userguide/vpc-security-groups.html)
- [AWS: Sharing objects with presigned URLs](https://docs.aws.amazon.com/AmazonS3/latest/userguide/using-presigned-url.html)
- [AWS: Managing your costs with AWS Budgets](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html)

---

[← 50. CI/CD for machine learning: releasing without fear](../50-ci-cd-ml/README.md) &nbsp;·&nbsp; [52. Drift: noticing that the world has changed →](../52-drift-monitoring/README.md)
