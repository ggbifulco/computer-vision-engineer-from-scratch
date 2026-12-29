[Computer Vision Engineer from scratch](../../../README.md) / [The basics of images](../README.md)

# Git, environments and tests: working without fear of breaking everything

The tools every project takes for granted. You find out how Git recognises files, solve a conflict, write your first tests and find in 6 checks, out of 60 commits, the one that broke everything.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/06-git-testing/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/git-testing)

## Why you need it

Ada and Bruno write together a program that reads prices from old price lists. They exchange the files by email. After a month the folder contains `prices.py`, `prices_new.py`, `prices_new_WORKS.py` and `prices_bruno.py`. One Friday evening a customer calls: a price of over a million can no longer be read.

- *When did it stop working?* Nobody knows.
- *What has changed since then?* Many things.
- *Can we go back to yesterday?* Which file was yesterday's?
- *It works on Bruno's computer, though.* Bruno has different versions of the libraries.

These are four different problems, and they have three solutions you find in any team:

- **Git** keeps the history of the code and lets several people work together;
- **automatic tests** check in a few seconds that everything still works;
- **environments** make sure the program finds the same libraries on every computer.

In this path we will use them all the time: projects live in a repository, and later on the tests will decide whether a version can go online. Here you learn them from the bottom, rebuilding the main pieces. At the end you find in 6 checks, out of 60 commits, the one that broke the prices.

## How it works

### Git keeps snapshots

A folder controlled by Git is called a **repository**, often shortened to *repo*. Whenever you want, you ask Git to fix the state of all the files: that snapshot is called a **commit**. Together with the files it saves who made it, when, a message and a pointer to the previous commit.

![Each commit points to the one before](figures/chain.en.svg)

*Commits form a chain. To go back to yesterday you follow the chain backwards.*

Codes like `3a5d788` are the names of the commits. They are not consecutive numbers: Git computes them from the content, with a function called a **hash**. It is a kind of fingerprint:

$$\text{name} = \text{hash}(\text{content})$$

The same content always gives the same name, on any computer. If a comma changes, the name changes completely. The name of a commit also depends on the commit before it, so nobody can quietly touch up the past: all the following names would change.

### The four places

The hard part, at the beginning, is understanding where a change is. There are four places.

![From the file you are writing to the shared copy](figures/places.en.svg)

*Until you run `git push`, your commits exist only on your computer.*

1. **The folder**, where you edit files as always.
2. **The staging area**, the list of changes that will go into the next commit. It is there so you can choose: if you fixed a bug and meanwhile changed a colour, you can make two separate commits.
3. **The local repository**, with the whole history.
4. **The remote repository**, for example on GitHub, which the others can see.

### Working in two: branches

A **branch** is a label attached to a commit, which moves forward when you add a new one. `main` is the main one. When a piece of work begins, Bruno creates a branch and can make as many commits as needed without touching `main`. At the end the two are joined, with an operation called a **merge**.

If Ada and Bruno touched different places, Git does everything on its own. If they changed **the same line**, it stops: it is a **conflict**, and someone has to choose.

### A test is a question with the answer already written

A **test** is a small function that calls your code with a known input and checks the result. If the result is right nothing happens, otherwise it raises an error. You write it once and run it a thousand times.

Tests are not all the same:

![Many small tests, a few large ones](figures/pyramid.en.svg)

*When a small test fails, it also tells you where to look.*

- **Unit tests** try a single function. You have hundreds, and they take a few milliseconds.
- **Integration tests** try several pieces together, for example the code and the database.
- **End-to-end tests** try the system the way a person uses it. They are slow and break often: a few are enough, on the most important paths.

### Halving the suspects

Something broke and you have 60 commits to check. Looking at them one by one takes long. But if you know that at the beginning it worked and at the end it does not, try the one in the middle. If it works, the culprit comes later; if it does not, it is that one or an earlier one. In one go you have thrown away 30 commits. If you go on like this, the number of checks is

$$\text{checks} \approx \log_2(\text{commits})$$

that is, how many times you can divide by 2 before reaching 1. For 60 commits about 6, for a million about 20. In Git this method is called **bisect**.

### One environment per project

A Python program uses libraries written by others, and every library changes over time. A **virtual environment** is a folder with the libraries of a single project: so project A can use an old version and project B a new one.

What is left is writing down *which* versions. There are two files. The first says what you want, for example "numpy". The second, the **lock**, lists the exact versions you installed, including the libraries used by your libraries.

## Build it

### Step 1: the fingerprint of a file

We use real Git, called from Python, in a temporary folder. The `git` function runs a command and returns what it prints; `who` contains a fake name and date, so the codes come out the same on your computer too.

`our_id` computes the fingerprint on its own: it takes the content of the file, puts the word `blob` and the length in front of it, and applies the SHA-1 hash.

```python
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
```
```text
git says: ef3982168bc73c1c176a7fac26915fa3ef269a97
we say:   ef3982168bc73c1c176a7fac26915fa3ef269a97
one digit changed: 6f41a9f235c541769afb9a0cd7ba48fbe533dfe5
```

The first two lines are identical: the name Git gives a file is all here, with no magic. And going from 0.5 to 0.6 is enough to get a code that looks nothing like the first.

### Step 2: the first commits

`prices.py` contains a function that turns `1.234,50 €` into a number. In Italian the dot separates thousands and the comma the decimals; in Python it is the other way round. We make a commit, a change and a second commit.

```python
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
```
```text
status: ?? prices.py
-    text = text.replace("€", "").strip()
+    text = text.replace("€", "").replace("EUR", "").strip()
5425a95 Accept EUR as well as the euro sign
3a5d788 Read Italian prices
tree 360b6e6c9bc76099a886ba712240859112a8f395
parent 3a5d788ac9029151fa501de786aff6a0a959e12d
author Ada <ada@example.com> 1767258000 +0000
```

Let us read the output from the top:

- `??` next to a file means "I do not know it yet";
- in `git diff` the line with the minus is the old one, the line with the plus is the new one;
- `git log` shows the history, most recent first;
- the last piece shows how a commit is made: `tree` is the fingerprint of the whole folder, `parent` is the commit before.

Note the messages: "Accept EUR as well as the euro sign" is clear even a year from now. "Various changes" is not. A good message says **what** changes and, if it is not obvious, **why**.

### Step 3: two people, the same line

Bruno wants to handle empty prices, Ada wants to choose the currency. Both add a parameter to the same function, each in their own branch.

```python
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
```
```text
Automatic merge failed; fix conflicts and then commit the result.
<<<<<<< HEAD
def parse(text, currency='EUR'):
=======
def parse(text, empty=None):
>>>>>>> empty-prices
    """'1.234,50 €' -> 1234.5"""
*   514992b Merge empty-prices
|\
| * 56a1bdd Allow a value for empty prices
* | c3e2f09 Choose the currency
|/
* 5425a95 Accept EUR as well as the euro sign
* 3a5d788 Read Italian prices
```

![The same place, changed in two ways](figures/merge.en.svg)

*A conflict is not a mistake: it is Git asking for an opinion.*

Git writes both versions inside the file. Between `<<<<<<<` and `=======` there is the one from `main`, between `=======` and `>>>>>>>` Bruno's. To solve it you edit the text until you have the right version, here with **both** parameters, remove the three markers and commit.

The final drawing, made of asterisks, shows the history splitting and coming together again.

### Step 4: the first tests

Six tests, six questions with the answer already written. `assert` checks that something is true and, if it is not, raises an error. `run` does in miniature what **pytest** does, the most used tool in Python: it runs all the functions and counts those that fail.

```python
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
```
```text
5 passed, 1 failed ["test_empty: ValueError could not convert string to float: ''"]
6 passed, 0 failed []
```

One test fails, and it is right: Bruno added the `empty` parameter but never used it. Nobody had noticed. One more line and the six tests are green.

The cycle is always this: **red, fix, green, commit**.

### Step 5: who broke the prices?

Weeks go by and 60 clean-up commits arrive. The six tests are green, and yet the customer can no longer read `1.234.567,00 €`. We write their question in `big` and look for the first commit where the answer is wrong.

```python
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
```
```text
the six tests today: all green
6 checks out of 60: Cleaning, part 43
['+    return float(text.replace(".", "", 1).replace(",", "."))']
```

![Six checks for sixty commits](figures/bisect.en.svg)

*Grey is the area still under suspicion. It halves on every line.*

The culprit is number 43, and the line says it all: `replace(".", "", 1)` removes **only the first** dot. With `1.234,50` that is fine, with two dots it is not.

Two practical lessons. The first: small commits help. If the 60 changes had been a single commit, you would only know the problem is somewhere in there. The second: green tests say that **what you tried** works, not everything.

### Step 6: letting the computer invent the cases

Nobody had thought of a price with two dots. Instead of listing cases by hand, we can state a **property** that must always hold: if I write a price and read it again, I must find the same number. Then we let the computer invent a thousand prices.

```python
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
```
```text
today:   wrong after 2 tries: -91.903.124,36 €
repaired: 1000 prices, all right
tests: False -> True
```

It finds a counterexample at the second try. This way of testing code is called **property-based testing**, and in Python the Hypothesis library does it, also looking for the simplest possible case to show you.

The last part is a habit to pick up: **every solved bug leaves a test behind**. The new one fails on the broken code and passes on the repaired one, so if the mistake comes back you find out at once.

### Step 7: the same program two years from now

An invented shop of libraries, with their release dates. `install` does what `pip` does: if you do not ask for a version, it takes the newest.

```python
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
```
```text
2024 without lock: {'numpy': '2.0', 'charts': '3.10'}  with lock: {'numpy': '2.0', 'charts': '3.10'}
2026 without lock: {'numpy': '2.4', 'charts': '4.0'}  with lock: {'numpy': '2.0', 'charts': '3.10'}
```

![The same command, two years later](figures/lock.en.svg)

*The lock does not stop you from updating. It makes it happen when you decide.*

Without a lock, whoever installs the project in 2026 gets libraries that did not exist in 2024: maybe they work, maybe not. That explains "it works on my computer". With the lock the environment is the same.

Run it: `python learn.py run 6`.

## In production

### A day with Git

```bash
git switch main && git pull                 # start from the latest version
git switch -c fix-large-prices              # a branch with a name that says what it is for
# ... edit, run the tests ...
git status                                  # what changed?
git diff                                    # read your own changes before saving them
git add -p                                  # choose the changes piece by piece
git commit -m "Read prices above one million"
git push -u origin fix-large-prices         # then open a pull request on GitHub
```

A **pull request** is the request to merge your branch into `main`. On GitHub the others read the changes, comment and approve. Meanwhile an automatic service runs the tests: if they are red, the merge can be blocked.

### Recovering from mistakes

| What happened | Command | Is it safe? |
|---|---|---|
| I want to throw away the changes to a file | `git restore file.py` | No: the changes are lost |
| I put one file too many in the staging area | `git restore --staged file.py` | Yes |
| The message of the last commit is wrong | `git commit --amend` | Yes, if you have not pushed yet |
| A commit already shared is wrong | `git revert 5425a95` | Yes: it adds an opposite commit |
| I think I lost a commit | `git reflog` | Yes: it lists where you have been |

The rule that avoids the worst trouble: **do not rewrite history that others already have**. `git push --force` on `main` can delete another person's work.

### What must not go in

The `.gitignore` file lists what Git must ignore:

```text
.venv/            # the environment: it is rebuilt from the lock
__pycache__/
data/             # large files need another tool, such as DVC
*.pt              # weights of the models
.env              # passwords and API keys
```

A password that ended up in a commit stays in the history even if you delete the file. **Treat it as stolen**: the first thing to do is change it, then you clean the repository.

### Environments with uv

`uv` is a recent, fast tool that handles environment and lock together:

```bash
uv init prices && cd prices
uv add numpy                # writes pyproject.toml (what you want) and uv.lock (exact versions)
uv add --dev pytest         # needed to develop, not to run
uv run pytest               # runs inside the right environment
uv sync                     # on another computer: rebuilds the same environment
```

With the classic tools you do it like this: `python -m venv .venv`, then `pip install`, then `pip freeze > requirements.txt`. Both `pyproject.toml` and the lock go into Git.

### Tests with pytest

```python
import pytest
from prices import parse

@pytest.mark.parametrize("text, value", [("12,50 €", 12.5), ("1.234.567,00 €", 1234567)])
def test_parse(text, value):
    assert parse(text) == value

def test_rejects_words():
    with pytest.raises(ValueError):
        parse("expensive")
```

pytest finds by itself the files whose name starts with `test_`. `parametrize` repeats the same test on several cases, `raises` checks that the error arrives when it should.

### Testing code that uses models

With machine learning results are not exact and training is slow. This is what is usually tested:

| What | Example |
|---|---|
| The input data | No negative age, no empty column |
| The transformations | The same row always gives the same features |
| The shapes | 8 images in, 8 answers out |
| That training works | On 10 examples the network reaches almost zero error |
| Quality | Above a threshold, on a fixed set of examples |

Decimal numbers are compared with a tolerance: `0.1 + 0.2 == 0.3` is false, `pytest.approx` solves it. Random parts are fixed with a seed. Calls to paid services are replaced by a fake answer, and the real service is tried in a few separate tests.

## Where it breaks

- **A huge commit on Friday.** It contains ten different things, nobody can read it and bisect is no longer any use. Make one commit per idea.
- **`git add .` without looking.** This is how passwords and two-gigabyte files end up in the history. Read `git status` first.
- **A branch that lives for a month.** The further it gets from `main`, the more conflicts you will find. Better to merge small pieces often.
- **Tests that repeat the code.** If the test computes the result with the same formula, they are wrong together. Write the expected result by hand.
- **Tests that sometimes fail.** They depend on the time, the network or chance. After a week nobody looks at red any more: repair them or remove them.
- **Chasing 100% coverage.** Coverage says which lines were executed, not whether the result was right. In step 5 the broken line was executed by all the tests.
- **Updating all the libraries together with the change.** If something breaks you do not know who is to blame. Updating the lock deserves its own commit.

## Key terms

| Term | What it means |
|---|---|
| Repository | A folder whose history Git keeps |
| Commit | A snapshot of all the files, with author, date and message |
| Hash | A code computed from the content: change the content and the code changes |
| Staging | The list of changes that will go into the next commit |
| Branch | A label on a commit, to work without touching `main` |
| Merge | Joining two branches |
| Conflict | Two different versions of the same lines, to choose from |
| Pull request | The request to merge a branch, reviewed by others |
| Bisect | Looking for the guilty commit by halving every time |
| Unit test | The check of a single function |
| Property-based testing | Trying a general rule on cases invented by the computer |
| Virtual environment | The libraries of a single project, kept apart from the others |
| Lock | The list of the exact versions installed |

## Exercise: A small Git that finds the culprit

Write the heart of Git: files recognised by their content, linked commits, three-way merge and the search for the commit that broke something.

- **`blob_id`** computes the name Git gives a file. *Hint: SHA-1 of `blob`, a space, the length in bytes, a zero byte, then the content.*
- **`Repo.commit`** saves a snapshot of all the files and returns the name of the commit. The same content with the same parent and the same message must give the same name. *Hint: sort the file names before computing the hash, and include the parent too.*
- **`Repo.log`** lists the messages from the most recent, following the parents.
- **`merge3`** joins two versions knowing the one they started from, file by file. *Hint: if only one of the two changed a file, that one wins. If both changed it in different ways, it is a conflict. A deleted file counts as `None`.*
- **`first_bad`** finds the first broken commit with as few checks as possible. *Hint: the first in the list is good and the last is broken, so there is no need to check them.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 6
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Move the culprit.** In step 5 introduce the bug at commit 7 instead of 43. How many checks do you need? *Hint: the number depends on how many commits there are, and hardly at all on where the mistake is.*
2. **A real conflict.** Create a repository with a three-line file, change the same line in two branches and solve the conflict from the terminal. Then repeat changing lines far apart. *Hint: in the second case Git asks nothing.*
3. **Automatic bisect.** Redo the search of step 5 with the real command, `git bisect run python check.py`. *Hint: `check.py` must end with `exit(1)` if the price is wrong. First you mark a good commit and a broken one with `git bisect good` and `git bisect bad`.*
4. **A property of your own.** Take a function you wrote and find a rule that holds for any input. *Hint: there and back, order that does not matter, a result that cannot be negative.*

**Done when** a project of yours is on GitHub with at least ten small, readable commits, has a lock, the tests pass on another computer starting from a clone, and you fixed a bug by writing the test first.

## Check your understanding

**1. What does a commit contain?**

- **A.** Only the lines that changed
- **B.** A snapshot of all the files, plus the link to the commit before
- **C.** A copy of the folder compressed in a zip file

<details>
<summary>Answer</summary>

**B.** The changed lines you see with git diff are computed by comparing two snapshots. Files that stayed the same are not copied again.

</details>

**2. Git reports a conflict. What happened?**

- **A.** Two branches changed the same lines in different ways
- **B.** The file is damaged
- **C.** Someone deleted the history

<details>
<summary>Answer</summary>

**A.** Git does not know which of the two versions is right. A person decides, because they know what the code means.

</details>

**3. You have 1,000 commits and just one introduced a bug. How many checks do you need at most, halving every time?**

- **A.** About 500
- **B.** About 100
- **C.** About 10

<details>
<summary>Answer</summary>

**C.** Each check throws away half of the remaining commits, and 2 multiplied by itself 10 times is 1,024.

</details>

**4. A customer reports a mistake. What is the first thing to write?**

- **A.** The fix
- **B.** A test that fails because of that mistake
- **C.** An apology in the code

<details>
<summary>Answer</summary>

**B.** The red test proves you understood the problem. When it turns green you know you solved it, and if the mistake comes back you notice.

</details>

**5. The dependency file only says numpy, with no version. What do you risk?**

- **A.** Nothing, the same one is always installed
- **B.** That in a year the same command installs a different version
- **C.** That numpy does not install

<details>
<summary>Answer</summary>

**B.** With no version you get the newest one of the moment. The lock file writes the exact numbers, so you get the same environment a year from now too.

</details>

## Go deeper

- [Pro Git: the free book](https://git-scm.com/book/en/v2)
- [pytest: get started](https://docs.pytest.org/en/stable/getting-started.html)
- [uv: working on projects](https://docs.astral.sh/uv/guides/projects/)

---

[← 5. Camera geometry: from pixels to metres](../05-camera-geometry/README.md) &nbsp;·&nbsp; [7. Functions, exponentials and logarithms →](../../02-neural-networks-from-scratch/07-functions-exp-log/README.md)
