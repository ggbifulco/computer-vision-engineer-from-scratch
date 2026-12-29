[Computer Vision Engineer from scratch](../../../README.md) / [Towards a senior role](../README.md)

# Final project: a line to rescue

English · [Italiano](README.it.md) &nbsp;|&nbsp; About 24 hours

A jam factory uses a camera to find cracked jars, 25 a second. In the demo it worked perfectly. On the line it does not, and the line manager is about to switch it off:

- one good jar in five ends up in the bin, and most of the cracked ones get through;
- after a few seconds the ejector hits the wrong jar;
- one morning the camera cable was loose, the photos were black, and for two hours everything got through without anyone noticing;
- for a month the lamp has been getting weaker, and the control panel says that all is well.

| File | What it holds |
|---|---|
| `system/vision.py` | Finding the jar, scoring the crack, choosing the threshold |
| `system/line.py` | Receiving the photos, deciding, moving the ejector |
| `system/world.py` | The camera, the photo archive and the disk, simulated. **Not to be touched** |
| `check.py` | Four shifts in real time, and the promises. It takes about two minutes |

Between the photo and the ejector there are 250 milliseconds. A right decision after 251 hits the jar behind.

## Start from the measurements

```bash
cd stages/09-towards-a-senior-role/project
python check.py
```

Each line is a promise made to those who use the system: what was measured, and what was promised. Many say FAIL. At the end none must.

The times depend on your computer. If it is much slower than an ordinary laptop, you can relax the ones in seconds, writing why in your document. The others stay as they are.

## What to do

1. **Read, then guess.** Before running anything, write down which faults you see in the code and what each one should cause. You will find out how good your eye is.
2. **Measure.** Link each FAIL to a cause. If you cannot, add a measurement of your own: `check.py` only sees what comes out.
3. **One fault at a time.** For each one: the measure before, the smallest correction, the measure after, a commit. Changing everything together you would not learn what was needed.
4. **Add a test for each fault**, so that it does not come back.
5. **Write the document**, starting from [DESIGN.md](DESIGN.md). Two pages, no more.
6. **Defend it.** Give it to someone in the field and have them ask you the questions below. If you have nobody, record yourself answering out loud.

## The questions they will ask you

- The factory doubles the speed of the belt. What breaks first, and how do you know without trying on the line?
- When the system cannot see, it throws the jar away. Who decided that, and what does it cost on a day with a faulty camera?
- A new jam arrives, a green one. What do you check before letting it through?
- In place of your filter someone proposes a neural network. With which measures do you decide?

## When you are done

[FAULTS.md](FAULTS.md) lists the faults one by one, and `solution/` holds a repaired version, to be tried with `python check.py --solution`. It is one solution, not the only one: if yours is different and keeps the promises, explain why it is better.

**Done when:**

- [ ] Every promise in check.py is kept, three times in a row
- [ ] For each fault you wrote how you found it, the measure before and the measure after
- [ ] A two-page document explains the choices, the rejected alternatives and when they will no longer be enough
- [ ] You defended the document in front of someone in the field, and noted what they made you change
