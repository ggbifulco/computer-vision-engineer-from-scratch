"""Runs the line in real time and compares the system with the promises made to the factory.

python check.py              your system, in the folder system/
python check.py --solution   the reference solution, for afterwards
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "solution"), str(HERE / "system")] if "--solution" in sys.argv else [str(HERE / "system")]

from line import Line  # noqa: E402
from vision import calibrate  # noqa: E402
from world import DEADLINE, archive, photo  # noqa: E402

EVERY = 0.04  # seconds between two jars: 25 a second


def shift(threshold, seconds=6, light=lambda i: 1.0, lost=0.0, black=0.0, seed=2):
    """One run of the belt. What happened to each jar, and the state of the light in the control room"""
    rng = np.random.default_rng(seed)
    n = int(seconds / EVERY)
    cracked = rng.random(n) < 0.15
    dark = rng.random(n) < black
    images = [np.zeros((240, 320, 3), np.uint8) if d else photo(rng, c, light(i)) for i, (c, d) in enumerate(zip(cracked, dark))]
    seen = rng.random(n) >= lost
    pushed, begin = [], time.perf_counter() + 0.05
    line = Line(threshold, lambda jar: pushed.append((jar, time.perf_counter())))
    warned = None
    for i, image in enumerate(images):
        time.sleep(max(0, begin + i * EVERY - time.perf_counter()))
        if seen[i]:
            line.photo(i, image, begin + i * EVERY)
        if warned is None and not line.healthy:
            warned = i
    line.stop()
    out = np.zeros(n, bool)
    late = 0
    for jar, when in pushed:
        behind = when - (begin + jar * EVERY) - DEADLINE
        if behind > 0:  # the jar is gone: the air hits whoever is passing now
            late += 1
            jar += int(np.ceil(behind / EVERY))
        if 0 <= jar < n:
            out[jar] = True
    unseen = dark | ~seen
    return dict(sold=float((~out[cracked & ~unseen]).mean()), wasted=float(out[~cracked & ~unseen].mean()),
                unseen=int((~out[unseen]).sum()), late=late, warned=warned, n=n)


def main():
    print("Calibrating on the archive...", flush=True)
    threshold = calibrate(*archive())
    failed = 0
    print(f"{'':52}{'measured':>10}{'promised':>12}")

    def promise(name, value, target, form):
        nonlocal failed
        ok = value <= target
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name:49}{form.format(value):>8}{('at most ' if target else '') + form.format(target):>16}", flush=True)

    r = shift(threshold)
    promise("cracked jars sold", r["sold"], 0.10, "{:.0%}")
    promise("good jars thrown away", r["wasted"], 0.05, "{:.0%}")
    promise("pushes that arrived too late", r["late"], 0, "{:.0f}")
    r = shift(threshold, lost=0.04, seed=3)
    promise("cracked jars sold, when the camera loses photos", r["sold"], 0.20, "{:.0%}")
    promise("good jars thrown away, same shift", r["wasted"], 0.05, "{:.0%}")
    promise("jars sold without anyone having seen them", r["unseen"], 0, "{:.0f}")
    r = shift(threshold, black=0.08, seed=4)
    promise("jars sold after a black photo", r["unseen"], 0, "{:.0f}")
    r = shift(threshold, light=lambda i: 1 - 0.4 * i / 150, seed=5)
    promise("cracked jars sold while the lamp fades", r["sold"], 0.20, "{:.0%}")
    promise("light lost before the control room is told", 1.0 if r["warned"] is None else 0.4 * r["warned"] / 150, 0.25, "{:.0%}")
    print(f"\n{'Every promise is kept.' if not failed else f'{failed} promises broken.'}")
    return failed


if __name__ == "__main__":
    sys.exit(bool(main()))
