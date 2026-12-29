[Computer Vision Engineer from scratch](../../README.md)

# Stage 9: Towards a senior role

*Level: Senior.* Preparing for senior roles: reading a paper critically, finding what slows things down, keeping a service promise, designing a system from the lens to the action and getting a decision accepted.

English · [Italiano](README.it.md)

## Lessons

- **54. [Reading a paper and redoing its experiment](54-reading-papers/README.md)** (160 min): Every week a method comes out that beats all the others. You learn to understand in five minutes whether you need it, to redo its experiment with ten seeds, to take it apart piece by piece and to find out how much is left in a fair comparison.
- **55. [Profiling: where time and memory go, on CPU and GPU](55-profiling-performance/README.md)** (160 min): Before optimising you measure. You build a profiler, find out why the same sum can be ten times slower, what really holds a GPU back and how to measure without being fooled.
- **56. [Reliability: measurable promises, load and incidents](56-reliability-slo/README.md)** (170 min): A service that works is not enough: it has to keep working. You set a target, build alarms that ring only when needed, find the point where the system collapses and learn from a fault.
- **57. [Designing a computer vision system, from the lens to the interview](57-vision-system-design/README.md)** (180 min): The model is a quarter of the work. You design the quality control of a line making ten jars a second: optics, timing, a threshold in euros, evidence, bandwidth, ageing lights. Then two interview cases.
- **58. [Leading a technical project: deciding, writing, helping others grow](58-technical-leadership/README.md)** (150 min): The part of senior work that is not code. You estimate honestly, choose between building and buying with numbers, write a design doc, give useful code reviews and find where the team depends on a single person.

## Project: Final project: a line to rescue

You inherit a factory's quality control, 25 jars a second. In the lab it worked, on the line it throws away good jars and hits the wrong ones. There are nine faults: find them with measurements, repair them in real time and defend your choices.

About 24 hours. **Done when:**

- [ ] Every promise in check.py is kept, three times in a row
- [ ] For each fault you wrote how you found it, the measure before and the measure after
- [ ] A two-page document explains the choices, the rejected alternatives and when they will no longer be enough
- [ ] You defended the document in front of someone in the field, and noted what they made you change

**[Open the project](project/README.md)**
