"""The numbers behind a decision

Instructions in README.md. Check your work with: python learn.py check 58
"""
def choose(options, weights, minimum=None):
    """options {name: {criterion: mark}}, weights {criterion: weight}, minimum {criterion: lowest mark accepted}.

    Returns [(name, weighted average)], best first; ties in alphabetical order. Options below a minimum are left out.
    """
    raise NotImplementedError("your turn")


def break_even(build, buy):
    """Two lists of monthly costs. The first month (from 1) in which the total of build is below the total of buy, or None."""
    raise NotImplementedError("your turn")


def worth_trying(confidence, cost_of_mistake, trial_cost, trial_right):
    """confidence: chance that our favourite is right. After the trial we follow it, and it is right with chance trial_right."""
    raise NotImplementedError("your turn")


def waiting_days(open_jobs, finished, days):
    """Average days a job stays in the team, if `finished` jobs were completed in `days` days."""
    raise NotImplementedError("your turn")


def at_risk(history, here, share=0.2):
    """history {file: [author of each change]}, here: people still in the team.

    {file: the only person who knows it, or None}, only for files known by at most one person here.
    """
    raise NotImplementedError("your turn")


def review_order(comments):
    """comments: [(kind, text)] with kind "blocking", "question" or "optional". Returns them in that order."""
    raise NotImplementedError("your turn")
