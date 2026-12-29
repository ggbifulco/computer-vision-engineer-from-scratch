"""Cloud basics: permissions, networks, secrets and costs

Before putting anything online you must know who can touch it, who can reach it and what it costs when nobody uses it. You build miniature versions of the permission check, a firewall, expiring links and a bill with real prices.
https://futureintelligence.space/academy/paths/computer-vision-engineer/cloud-basics
"""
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
