[Computer Vision Engineer from scratch](../../../README.md) / [Computer vision in production](../README.md)

# From laptop to device: ONNX, TensorRT and int8

The model works on your computer, but it has to run in a camera. You export it, find out why a different resize ruins everything, shrink it to a quarter and find what really slows it down.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/43-onnx-edge/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/onnx-edge)

## Why you need it

You have a model that recognises faulty parts. On your laptop it works. The customer wants to mount it in a box the size of a book, above a conveyor belt, without internet, at 40 degrees in summer.

There is no PyTorch in that box. Memory is scarce, the processor is a different one, and the program that takes the photos is written in C++ by another company.

It is called **edge computing**: the calculation happens where the data is born, instead of in a distant cloud. The reasons for doing it are concrete: an answer in a few milliseconds, no network needed, and the images do not leave the plant.

Many job ads in computer vision ask for exactly this. And it is where many projects stop, almost always for the same three reasons: the preprocessing changes without anyone noticing, the compression is done with the wrong data, the wrong piece is optimised.

In this lesson you cause all three on purpose, so you will recognise them.

## How it works

### A common format

A PyTorch model is Python code plus a file of weights. To run it you need the whole environment. **ONNX** is a format that describes the model as a **graph**: a list of operations (convolution, sum, ReLU...) with arrows saying which result goes where, and the weights inside.

![One file, many engines](figures/journey.en.svg)

*You export once, then choose the engine suited to the device.*

What runs the graph is called a **runtime**, or inference engine. Each manufacturer has its own, optimised for its chips. **TensorRT** is NVIDIA's, and you find it in almost all the ads that mention **Jetson**, the family of small computers with a GPU used on robots and cameras.

### What an engine does

Before running the graph, it simplifies it. The classic example is batch normalization. During training it is needed; afterwards it is only a multiplication and a sum with fixed numbers, which can be built into the weights of the convolution.

![Two operations become one, with the same result](figures/fusion.en.svg)

*It is called fusion. In step 2 you will see that BatchNorm has really disappeared from the file.*

Then it can use smaller numbers:

| Format | Bytes per number | When |
|---|--:|---|
| float32 | 4 | The starting point |
| float16 | 2 | On GPU, almost always without losses |
| int8 | 1 | On CPU, dedicated chips and when speed is not enough. It needs calibration |

### The time of a photo

The model is only one stage. Before it there is the photo to receive and decode, then the resizing, afterwards the boxes to filter and the result to send.

$$\text{photos per second} = \frac{1000}{\text{milliseconds per photo}}$$

If the stages work **in line**, the milliseconds add up. If they work **in parallel**, as on an assembly line, the slowest sets the pace. In both cases, speeding up a stage that is not the slowest helps little.

## Build it

### Step 1: the starting model

A small CNN that recognises digits. The thing to keep an eye on is `prepare`: it enlarges the photo and centres the values. **It is part of the model**, even though it sits outside the network.

```python
import tempfile, time
from collections import Counter
from pathlib import Path
import numpy as np
import onnx, onnxruntime as ort, torch
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
from sklearn.datasets import load_digits
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)
folder = Path(tempfile.mkdtemp())

digits = load_digits()
raw, y = digits.images.astype(np.float32), digits.target      # 8 x 8 photos, values from 0 to 16

def prepare(photos):
    """What happens to every photo BEFORE the network: resize to 64 x 64, center the values"""
    x = F.interpolate(torch.tensor(photos)[:, None], size=(64, 64), mode="bilinear")
    return ((x / 16 - 0.3) / 0.37).numpy()

block = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.ReLU())
net = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 128),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10))
X, Y = torch.tensor(prepare(raw)), torch.tensor(y)
opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
for epoch in range(4):
    for i in torch.randperm(1300).split(64):
        opt.zero_grad(); F.cross_entropy(net(X[i]), Y[i]).backward(); opt.step()
net.eval()
test, answers = raw[1300:], y[1300:]
with torch.inference_mode(): right = (net(X[1300:]).argmax(1) == Y[1300:]).float().mean()
print(f"PyTorch: {right:.1%} right, {sum(p.numel() for p in net.parameters()):,} weights")
```
```text
PyTorch: 95.0% right, 242,250 weights
```

### Step 2: exporting and checking

`dynamic_shapes` says that the number of photos can change. Without it the file would accept only groups of 2, like the one used in the export. Then we compare the results with PyTorch's.

```python
torch.onnx.export(net, (X[:2],), str(folder / "model.onnx"), input_names=["photo"],
                  output_names=["scores"], dynamic_shapes=({0: torch.export.Dim("batch")},),
                  dynamo=True, external_data=False, verbose=False)
graph = onnx.load(folder / "model.onnx").graph
print("operations:", dict(Counter(node.op_type for node in graph.node)))

def open_model(name, threads=2):
    how = ort.SessionOptions()
    how.intra_op_num_threads, how.log_severity_level = threads, 3
    s = ort.InferenceSession(str(folder / name), how, providers=["CPUExecutionProvider"])
    return lambda x: s.run(None, {"photo": x})[0]                # from here on, no PyTorch

model = open_model("model.onnx")
for batch in (1, 7):                                             # sizes never seen during export
    with torch.inference_mode(): mine = net(X[:batch]).numpy()
    print(f"batch {batch}: largest difference {np.abs(mine - model(X[:batch].numpy())).max():.0e}")
```
```text
operations: {'Conv': 4, 'Relu': 4, 'ReduceMean': 1, 'Reshape': 1, 'Gemm': 1}
batch 1: largest difference 2e-06
batch 7: largest difference 2e-06
```

The difference is two millionths: it is the same model. Always try with a number of photos different from the one used in the export, because that is where problems hide.

### Step 3: the preprocessing rewritten

The file is perfect. Now someone rewrites `prepare` on the device, with another library. We try four small differences.

```python
def score(model, prepare):
    return (model(prepare(test)).argmax(1) == answers).mean()

def center(x): return ((x / 16 - 0.3) / 0.37).astype(np.float32)

def corners(photos):                                  # same resize, other rule for the edges
    x = torch.tensor(photos)[:, None]
    return center(F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=True).numpy())

def nearest(photos): return center(photos.repeat(8, 1).repeat(8, 2)[:, None])      # copies pixels

ways = {"the same as in training": prepare,
        "other rule for the edges": corners,
        "pixels copied": nearest,
        "values not centered": lambda p: prepare(p) * 0.37 + 0.3,
        "values left at 0-16": lambda p: (prepare(p) * 0.37 + 0.3) * 16}
result = {name: score(model, way) for name, way in ways.items()}
for name, v in result.items(): print(f"{name:<26}{v:.1%}")
```
```text
the same as in training   95.0%
other rule for the edges  88.5%
pixels copied             12.7%
values not centered       9.3%
values left at 0-16       10.7%
```

![Same photo, same network, three ways of resizing](figures/prepared.en.svg)

*The first two look identical to the eye. They still cost 6 points.*

The most dangerous case is the second. With 12% you notice at once. With 88% you think "it is harder in the field" and live with it for months. Here the effect is strong because we enlarge tiny photos eight times. With normal photos it is usually smaller, but the direction is that.

**The defence:** save ten photos with the exact values that enter the network and those that come out. The program on the device must reproduce them, and the check must run at every change.

### Step 4: int8 and calibration

To use whole numbers from −128 to 127 the engine must know between which values the data moves at each point of the network. It finds out by passing a few dozen photos through: it is **calibration**. We do it twice, once with real photos and once with almost black ones.

```python
class Examples(CalibrationDataReader):
    """Photos from which the ranges of the values are measured"""
    def __init__(self, x): self.rows = iter([{"photo": x[i:i + 1]} for i in range(len(x))])
    def get_next(self): return next(self.rows, None)

def quantize(name, x):
    quantize_static(folder / "model.onnx", folder / name, Examples(x),
                    weight_type=QuantType.QInt8, per_channel=True)
    return open_model(name)

real = quantize("int8.onnx", prepare(raw[:100]))
dark = quantize("int8-wrong.onnx", prepare(raw[:100] * 0.1))  # calibrated on almost black photos
size = lambda name: (folder / name).stat().st_size / 1024
print(f"float32               {size('model.onnx'):>4.0f} KB   {score(model, prepare):.1%}")
print(f"int8, real photos     {size('int8.onnx'):>4.0f} KB   {score(real, prepare):.1%}")
print(f"int8, dark photos     {size('int8-wrong.onnx'):>4.0f} KB   {score(dark, prepare):.1%}")
```
```text
float32                961 KB   95.0%
int8, real photos      259 KB   94.8%
int8, dark photos      259 KB   28.6%
```

![A quarter of the size, if you calibrate with the right photos](figures/quantized.en.svg)

*Same code, same size, an unusable result.*

With dark photos the engine learned ranges that are too narrow, and all larger values are clipped. It is what happens if you calibrate by day a system that also works at night.

### Step 5: measuring time

Three rules: discard the first runs, do many tries, look at the **percentiles** and not the average. "95% within" means that only one photo in twenty takes longer.

```python
def clock(model, runs=300, warmup=30):
    one, times = prepare(test[:1]), []
    for _ in range(warmup + runs):
        start = time.perf_counter()
        model(one)
        times.append((time.perf_counter() - start) * 1000)
    return times[0], np.percentile(times[warmup:], [50, 95])

for name in ("model.onnx", "int8.onnx"):
    first, (p50, p95) = clock(open_model(name))
    print(f"{name:<11} first {first:5.2f} ms | half within {p50:.2f} | 95% within {p95:.2f}")
```
```text
model.onnx  first  0.42 ms | half within 0.17 | 95% within 0.28
int8.onnx   first  0.38 ms | half within 0.16 | 95% within 0.17
```

These are the times of my computer: yours will be different, and will change from one try to the next. Here int8 is about twice as fast. On another chip it may be four times faster, or even slower.

### Step 6: where the time goes

Example times for a camera, stage by stage.

```python
stages = {"decode": 14.0, "resize": 6.0, "network": 9.0, "boxes": 3.0, "send": 2.0}   # ms

def speed(stages):
    in_line, in_parallel = sum(stages.values()), max(stages.values())
    return f"{1000 / in_line:.0f} photos/s in line, {1000 / in_parallel:.0f} in parallel"

print("today:                ", speed(stages))
print("network twice as fast:", speed({**stages, "network": 4.5}))
print("decode twice as fast: ", speed({**stages, "decode": 7.0}))
```
```text
today:                 29 photos/s in line, 71 in parallel
network twice as fast: 34 photos/s in line, 71 in parallel
decode twice as fast:  37 photos/s in line, 111 in parallel
```

![Where the time goes for each photo](figures/stages.en.svg)

*Doubling the speed of the network removes 4.5 ms. That of decoding removes 7.*

In parallel the lesson is even clearer: speeding up the network changes nothing (71 photos per second before and after), because the limit is decoding.

Run it: `python learn.py run 43`.

## In production

### On a Jetson, with TensorRT

TensorRT takes the ONNX file and builds an **engine** for that precise GPU. It tries thousands of combinations and keeps the fastest, so it takes a few minutes.

```bash
# on the device itself, not on your laptop
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
trtexec --loadEngine=model.engine --iterations=1000   # prints the latencies
```

Things to know before starting:

- the engine works only with the GPU and the TensorRT version it was created with. Keep the ONNX file, and rebuild the engine at every update;
- start from **fp16**: almost free in accuracy, and often enough;
- with int8 use real photos for calibration, as in step 4;
- every unsupported operation goes back to the CPU, and the trip there and back costs more than the gain.

For YOLO models and similar there are tools that do export and engine in a single command. Handy, but do the check of step 2 anyway.

### Choosing the device before the model

| Device | Suited to | Engine |
|---|---|---|
| Jetson | Several cameras, robots, detection and segmentation | TensorRT |
| Intel mini PC | One or two cameras, offices and shops | OpenVINO |
| Phone | Apps for people | Core ML, LiteRT |
| Raspberry Pi, with or without accelerator | A simple task, low price | ONNX Runtime, LiteRT |
| Browser | Demos, privacy, no installation | ONNX Runtime Web |

Do it before training: on certain chips some architectures run well and others very badly. Take two or three ready-made models, measure them on the real device, then train the best.

### A case, from start to finish

Back to the box on the belt. The parts pass at 12 per second and the broken ones must be pushed away by a jet of air, half a second after the photo. The times are examples.

1. **The time available.** With 12 parts per second there are 83 ms for each. The jet fires after 500 ms, so there is room for delay, but not for pace.
2. **First measurement**, with a ready-made untrained model: 140 ms in line. The slowest stages are the network (70) and the resize, done on the CPU at full resolution (45).
3. **The cheapest move.** The camera can send an image that is already reduced. The resize falls to 6 ms without touching the model, and the total to 101.
4. **fp16 with TensorRT:** the network goes from 70 to 24 ms. Total 55, within the 83. Here you stop: int8 would bring more gain, but it is not needed, and every extra step is a risk to be checked.
5. **The final check:** 500 real parts, with the box closed and hot. You compare the device's decisions with those of PyTorch on the same photos. The few differences are looked at one by one.

The order matters. First the time available, then the measurement, then the simplest change, and you stop as soon as you are within it. Those who start from quantization often spend two weeks gaining the wrong milliseconds.

### Heat

![When it heats up, the device slows down](figures/heat.en.svg)

*A typical trend, with example numbers. The value that counts is the one on the right.*

A chip that is too hot slows itself down so as not to break. Test for at least half an hour, inside the final case, at the temperature of the real place.

### When there are a hundred devices

- **Remote updates:** signed, in groups, first on two devices and then on the others. With the ability to go back on their own if something is wrong.
- **Versions:** each result must carry the version of the model, of the preprocessing and of the engine.
- **Health:** photos per second, temperature, memory and last signal received, collected in one place.
- **Hard cases:** keep a few photos in which the model was in doubt, with the privacy rules already decided. They will be the data of the next training.

## Where it breaks

- **`if`s that depend on the data.** The export records the operations. A condition on the values of a photo can stay frozen on the path taken that time, or block the export.
- **Red and blue swapped.** Some libraries read colours the other way round. The model "almost" works, and nobody understands why.
- **Measuring on the laptop.** On the target chip the ranking between two models can be reversed.
- **Measuring only the network.** The customer sees the total time, from the light on the sensor to the output signal.
- **Looking only at the average.** If one photo in a hundred takes half a second, a robotic arm will certainly feel it.
- **int8 without redoing the sums.** After quantization recompute the metric of the task, on rare classes too: they are often the first to get worse.

## Key terms

| Term | What it means |
|---|---|
| Edge | The calculation done near where the data is born |
| ONNX | A common format for describing a model |
| Graph | The list of the operations and how they are connected |
| Runtime | The program that runs the graph |
| TensorRT | NVIDIA's engine, used on Jetsons |
| Fusion | Joining several operations into an equivalent one |
| Preprocessing | Everything done to the photo before the network |
| Calibration | Measuring with real photos the ranges of the values, to use int8 |
| Percentile (p95) | The time within which 95% of the photos finish |
| Thermal throttling | The automatic slowdown of a chip that is too hot |

## Exercise: Export, verify, find the slow stage

These are the three checks to do every time a model leaves your computer for a device.

- **`export`** creates the ONNX file, accepting any number of photos at a time. *Hint: it is step 2 of the lesson. Remember `model.eval()`, otherwise dropout and batch normalization behave as in training.*
- **`worst_gap`** compares PyTorch and the ONNX file on several inputs and returns the largest difference. *Hint: open the file with `ort.InferenceSession`, and for each input take `np.abs(...).max()`.*
- **`bottleneck`** receives the times of each stage and says which is the slowest, how much it weighs and how many photos per second you get, in line and in parallel. *Hint: discard the first frames, then use the median, which is not fooled by a single slowdown.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 43
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** The stages take 10, 5 and 25 ms. How many photos per second in line? And in parallel? If the slowest stage falls to 8 ms? *Hint: in the second case the limit becomes another stage.*
2. **Colours and scale.** Add to `ways` a version with inverted values (`16 - p`) and one with the photo moved by a pixel. Which does more damage? *Hint: `np.roll(p, 1, axis=2)`.*
3. **How many photos to calibrate.** Try with 1, 5, 20 and 100. From how many on does nothing change any more? *Hint: change `raw[:100]`.*
4. **The acceptance test.** Write a function that receives a model and ten photos saved with their results, and gives an error if one differs by more than 0.001. *Hint: `np.savez` to save, `np.abs(...).max()` to compare.*

**Done when** you have taken a detector to a real device (Raspberry Pi, phone or browser), have a table with the times of each stage after half an hour of work and have halved the slowest.

## Check your understanding

**1. What is ONNX for?**

- **A.** To train models faster
- **B.** To describe a model in a common format, which different engines can run
- **C.** To compress photos

<details>
<summary>Answer</summary>

**B.** The file contains operations and weights. Whoever runs it needs neither PyTorch nor your code.

</details>

**2. The export matches PyTorch, but on the device accuracy goes from 95 to 88%. What do you check first?**

- **A.** The learning rate
- **B.** The number of classes
- **C.** The preprocessing: resize, colour order, normalisation

<details>
<summary>Answer</summary>

**C.** On the device that part is usually rewritten with another library. In step 3 a different rule for the edges is enough.

</details>

**3. Which photos do you use to calibrate an int8 model?**

- **A.** Real, varied photos, similar to those the device will see
- **B.** Random noise, so there is no bias
- **C.** A single photo, that is enough

<details>
<summary>Answer</summary>

**A.** Calibration measures between which values the numbers move. With wrong photos, the real values are clipped.

</details>

**4. The network takes 9 ms out of 34 and you make it twice as fast. How much does the in-line system gain?**

- **A.** It becomes twice as fast
- **B.** About 15%, because the rest of the time does not change
- **C.** Nothing

<details>
<summary>Answer</summary>

**B.** From 34 to 29.5 ms. It is better to measure all stages first, then touch the slowest.

</details>

**5. Why is a two-minute test on the device not enough?**

- **A.** Because ONNX takes an hour to load
- **B.** Because two people are needed
- **C.** Because as it heats up the chip slows down to protect itself

<details>
<summary>Answer</summary>

**C.** It is called thermal throttling. Test for at least half an hour, inside the real case.

</details>

## Go deeper

- [PyTorch: torch.onnx](https://docs.pytorch.org/docs/stable/onnx.html)
- [ONNX Runtime documentation](https://onnxruntime.ai/docs/)
- [Ultralytics: NVIDIA Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson/)

---

[← 42. Quantization: smaller models](../42-quantization/README.md) &nbsp;·&nbsp; [44. C++ for computer vision: what you really need →](../44-cpp-for-vision/README.md)
