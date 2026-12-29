"""Permissions, doors, links and alarms: reference solution"""
import hashlib
import hmac
from fnmatch import fnmatchcase


def decide(rules, action, resource):
    """Returns "deny", "allow" or "default" (nobody spoke, so the request does not go through).

    rules: [{"Effect": "Allow" or "Deny", "Action": [patterns], "Resource": [patterns]}].
    A rule counts only if both an action and a resource match. In the patterns * stands for any text.
    """
    effects = {r["Effect"] for r in rules
               if any(fnmatchcase(action, a) for a in r["Action"])
               and any(fnmatchcase(resource, x) for x in r["Resource"])}
    return "deny" if "Deny" in effects else "allow" if "Allow" in effects else "default"


def reachable(doors, start):
    """All the pieces someone can get to from `start`, one step after another. Returns a set, without `start`.

    doors: {piece: [names accepted]}. The name "internet" means everybody, including your own pieces.
    """
    seen, todo = set(), [start]
    while todo:
        here = todo.pop()
        for piece, accepted in doors.items():
            if piece not in seen and piece != start and (here in accepted or "internet" in accepted):
                seen.add(piece)
                todo.append(piece)
    return seen


def sign(path, expires, key):
    """Given: the signature of a link. path: str, expires: int (seconds), key: bytes."""
    return hmac.new(key, f"{path}|{expires}".encode(), hashlib.sha256).hexdigest()


def open_link(path, expires, signature, key, now):
    """Returns "ok", "expired" or "invalid". A link with a wrong signature is always "invalid"."""
    if not hmac.compare_digest(signature, sign(path, expires, key)):
        return "invalid"
    return "ok" if now < expires else "expired"


def first_alarm(daily, budget, days=30, wait=5):
    """First day (from 1) on which the forecast for the month goes over the budget. None if never.

    forecast = spent so far / days passed * days. Before day `wait` it is too early to say.
    """
    spent = 0
    for day, cost in enumerate(daily, start=1):
        spent += cost
        if day >= wait and spent / day * days > budget:
            return day
    return None
