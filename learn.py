"""Your study companion. No dependencies beyond the course ones.

python learn.py            where you are
python learn.py next       the next lesson to do
python learn.py run 5      run the code of lesson 5
python learn.py check 5    test your exercise 5 and record it when it passes
python learn.py reset 5    forget that lesson 5 is done (your code is not touched)
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROGRESS = ROOT / ".progress.json"
LESSONS = {int(p.name[:2]): p for p in sorted(ROOT.glob("stages/*/[0-9][0-9]-*")) if p.is_dir()}


def title(folder):
    return (folder / "README.md").read_text(encoding="utf-8").split("\n# ", 1)[1].split("\n", 1)[0]


def done():
    try:
        return set(json.loads(PROGRESS.read_text(encoding="utf-8")))
    except (FileNotFoundError, ValueError):
        return set()


def save(numbers):
    PROGRESS.write_text(json.dumps(sorted(numbers)), encoding="utf-8")


def status():
    finished, stage = done() & LESSONS.keys(), None
    for n, folder in LESSONS.items():
        if folder.parent != stage:
            stage = folder.parent
            print(f"\n{title(stage)}")
        print(f"  [{'x' if n in finished else ' '}] {n:2d}  {title(folder)}")
    print(f"\n{len(finished)} of {len(LESSONS)} done")


def upcoming():
    finished = done()
    n = next((n for n in LESSONS if n not in finished), None)
    if n is None:
        print("Every lesson is done. Time for the final project.")
        return
    where = LESSONS[n].relative_to(ROOT).as_posix()
    print(f"Lesson {n}: {title(LESSONS[n])}\n  read   {where}/README.md\n  write  {where}/exercise.py\n  test   python learn.py check {n}")


def check(n):
    command = [sys.executable, "-m", "pytest", str(LESSONS[n]), "-q", "--tb=short"]
    code = subprocess.call(command, cwd=ROOT)
    if code == 0:
        save(done() | {n})
        print(f"\nLesson {n} done.\n")
        upcoming()
    return code


def main(args):
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    if not args:
        return status()
    if args == ["next"]:
        return upcoming()
    if len(args) == 2 and args[0] in ("run", "check", "reset") and args[1].isdigit():
        n = int(args[1])
        if n not in LESSONS:
            sys.exit(f"There is no lesson {n}: choose from 1 to {len(LESSONS)}.")
        if args[0] == "check":
            return check(n)
        if args[0] == "run":
            return subprocess.call([sys.executable, "-X", "utf8", str(LESSONS[n] / "lesson.py")])
        return save(done() - {n})
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
