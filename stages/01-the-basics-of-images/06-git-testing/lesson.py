"""Git, environments and tests: working without fear of breaking everything

The tools every project takes for granted. You find out how Git recognises files, solve a conflict, write your first tests and find in 6 checks, out of 60 commits, the one that broke everything.
https://futureintelligence.space/academy/paths/computer-vision-engineer/git-testing
"""
import hashlib
import os
import subprocess
import tempfile

folder = tempfile.mkdtemp()                                      # an empty folder to play in
who = {"GIT_AUTHOR_NAME": "Ada", "GIT_AUTHOR_EMAIL": "ada@example.com",
       "GIT_COMMITTER_NAME": "Ada", "GIT_COMMITTER_EMAIL": "ada@example.com",
       "GIT_AUTHOR_DATE": "2026-01-01T09:00:00Z", "GIT_COMMITTER_DATE": "2026-01-01T09:00:00Z",
       "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

def git(*words):
    """Runs a real git command in the folder and returns what it prints"""
    done = subprocess.run(["git", *words], cwd=folder, env=os.environ | who,
                          capture_output=True, text=True, encoding="utf-8")
    return (done.stdout + done.stderr).strip()

def write(name, content):
    with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as f:
        f.write(content)

def our_id(content):
    data = content.encode()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()

git("init", "-b", "main")
write("note.txt", "threshold = 0.5\n")
print("git says:", git("hash-object", "note.txt"))
print("we say:  ", our_id("threshold = 0.5\n"))
print("one digit changed:", our_id("threshold = 0.6\n"))

FIRST = '''def parse(text):
    """'1.234,50 €' -> 1234.5"""
    text = text.replace("€", "").strip()
    return float(text.replace(".", "").replace(",", "."))
'''
os.remove(os.path.join(folder, "note.txt"))
write("prices.py", FIRST)
print("status:", git("status", "--short"))
git("add", "prices.py")
git("commit", "-m", "Read Italian prices")

write("prices.py", FIRST.replace('"").strip()', '"").replace("EUR", "").strip()'))
print("\n".join(git("diff", "--unified=0").splitlines()[5:]))
git("commit", "-am", "Accept EUR as well as the euro sign")
print(git("log", "--oneline"))
print("\n".join(git("cat-file", "-p", "HEAD").splitlines()[:3]))

base = open(os.path.join(folder, "prices.py"), encoding="utf-8").read()
SIGNATURE = "def parse(text):"

git("switch", "-c", "empty-prices")                              # a branch for Bruno's work
write("prices.py", base.replace(SIGNATURE, "def parse(text, empty=None):"))
git("commit", "-am", "Allow a value for empty prices")

git("switch", "main")                                            # meanwhile, on main
write("prices.py", base.replace(SIGNATURE, "def parse(text, currency='EUR'):"))
git("commit", "-am", "Choose the currency")

print(git("merge", "empty-prices").splitlines()[-1])
print("\n".join(open(os.path.join(folder, "prices.py"), encoding="utf-8").read().splitlines()[:6]))

write("prices.py", base.replace(SIGNATURE, "def parse(text, currency='EUR', empty=None):"))
git("commit", "-am", "Merge empty-prices")
print(git("log", "--oneline", "--graph"))

def load(source):
    """Turns the text of prices.py into its function parse"""
    space = {}
    exec(source, space)
    return space["parse"]

def test_simple(parse): assert parse("12,50 €") == 12.5
def test_thousands(parse): assert parse("1.234,50 €") == 1234.5
def test_eur(parse): assert parse("EUR 7,00") == 7
def test_free(parse): assert parse("0 €") == 0
def test_minus(parse): assert parse("-3,20 €") == -3.2
def test_empty(parse): assert parse("") is None

TESTS = [test_simple, test_thousands, test_eur, test_free, test_minus, test_empty]

def run(parse, show=False):
    """What pytest does, in ten lines"""
    failed = []
    for test in TESTS:
        try:
            test(parse)
        except Exception as e:
            failed.append(f"{test.__name__}: {type(e).__name__} {e}".strip())
    if show: print(f"{len(TESTS) - len(failed)} passed, {len(failed)} failed", failed)
    return not failed

now = git("show", "main:prices.py")
run(load(now), show=True)
LINE = '    text = text.replace("€", "")'
fixed = now.replace(LINE, '    if not text.strip(): return empty\n' + LINE)
run(load(fixed), show=True)
write("prices.py", fixed + "\n")
git("commit", "-am", "Empty prices no longer crash")

good = git("rev-parse", "HEAD")
for n in range(1, 61):                                           # sixty ordinary commits
    code = open(os.path.join(folder, "prices.py"), encoding="utf-8").read()
    if n == 43: code = code.replace('.replace(".", "")', '.replace(".", "", 1)')
    write("prices.py", code + f"# cleaning, part {n}\n")
    git("commit", "-am", f"Cleaning, part {n}")
print("the six tests today:", "all green" if run(load(git("show", "HEAD:prices.py"))) else "red")

def big(parse): return parse("1.234.567,00 €") == 1234567        # a customer reports this one

commits = git("rev-list", "--reverse", f"{good}..HEAD").split()

def works(commit):
    try: return big(load(git("show", f"{commit}:prices.py")))
    except ValueError: return False

low, high, looked = -1, len(commits) - 1, 0                      # low works, high is broken
while high - low > 1:
    middle, looked = (low + high) // 2, looked + 1
    if works(commits[middle]): low = middle
    else: high = middle
print(f"{looked} checks out of {len(commits)}:", git("log", "-1", "--format=%s", commits[high]))
print([l for l in git("show", "--unified=0", commits[high]).splitlines() if l.startswith("+ ")])

import random

def price_text(value):
    """The way back: 1234.5 -> '1.234,50 €'"""
    return f"{value:,.2f} €".replace(",", "x").replace(".", ",").replace("x", ".")

def search(parse, tries=1000):
    """Invents prices, writes them, reads them again: they must come back equal"""
    rng = random.Random(0)
    for n in range(1, tries + 1):
        value = round(rng.uniform(-1, 1) * 10 ** rng.randint(0, 8), 2)
        try: ok = parse(price_text(value)) == value
        except ValueError: ok = False
        if not ok: return f"wrong after {n} tries: {price_text(value)}"
    return f"{tries} prices, all right"

broken = git("show", "HEAD:prices.py")
print("today:  ", search(load(broken)))
repaired = broken.replace('.replace(".", "", 1)', '.replace(".", "")')
print("repaired:", search(load(repaired)))

def test_two_dots(parse): assert big(parse)                      # the bug becomes a test
TESTS.append(test_two_dots)
print("tests:", run(load(broken)), "->", run(load(repaired)))

SHOP = {"numpy": [("1.26", 2023), ("2.0", 2024), ("2.4", 2025)],  # an invented package shop
        "charts": [("3.8", 2023), ("3.10", 2024), ("4.0", 2026)]}

def install(wanted, year):
    """No version written: you get the newest one that exists that year"""
    newest = {name: [v for v, born in SHOP[name] if born <= year][-1] for name in wanted}
    return {name: version or newest[name] for name, version in wanted.items()}

loose = {"numpy": None, "charts": None}
lock = install(loose, 2024)                                      # what "pip freeze" writes down
for year in (2024, 2026):
    print(year, "without lock:", install(loose, year), " with lock:", install(lock, year))
