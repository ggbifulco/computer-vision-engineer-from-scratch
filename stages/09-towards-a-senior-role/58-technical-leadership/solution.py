"""The numbers behind a decision: reference solution"""
def choose(options, weights, minimum=None):
    """options {name: {criterion: mark}}, weights {criterion: weight}, minimum {criterion: lowest mark accepted}.

    Returns [(name, weighted average)], best first; ties in alphabetical order. Options below a minimum are left out.
    """
    kept = {n: m for n, m in options.items() if all(m[c] >= low for c, low in (minimum or {}).items())}
    total = sum(weights.values())
    scores = [(n, sum(weights[c] * m[c] for c in weights) / total) for n, m in kept.items()]
    return sorted(scores, key=lambda x: (-x[1], x[0]))


def break_even(build, buy):
    """Two lists of monthly costs. The first month (from 1) in which the total of build is below the total of buy, or None."""
    a = b = 0
    for month, (x, y) in enumerate(zip(build, buy), 1):
        a, b = a + x, b + y
        if a < b:
            return month
    return None


def worth_trying(confidence, cost_of_mistake, trial_cost, trial_right):
    """confidence: chance that our favourite is right. After the trial we follow it, and it is right with chance trial_right."""
    return trial_cost + (1 - trial_right) * cost_of_mistake < (1 - confidence) * cost_of_mistake


def waiting_days(open_jobs, finished, days):
    """Average days a job stays in the team, if `finished` jobs were completed in `days` days."""
    return open_jobs * days / finished


def at_risk(history, here, share=0.2):
    """history {file: [author of each change]}, here: people still in the team.

    {file: the only person who knows it, or None}, only for files known by at most one person here.
    """
    out = {}
    for file, authors in history.items():
        known = [p for p in set(authors) if p in here and authors.count(p) >= share * len(authors) - 1e-9]
        if len(known) <= 1:
            out[file] = known[0] if known else None
    return out


def review_order(comments):
    """comments: [(kind, text)] with kind "blocking", "question" or "optional". Returns them in that order."""
    return sorted(comments, key=lambda c: ("blocking", "question", "optional").index(c[0]))
