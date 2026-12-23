[Computer Vision Engineer from scratch](../../../README.md) / [In the field](../README.md)

# From GPU to device: ONNX and edge

Exporting, checking equivalence and measuring the latency that matters.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/25-onnx-edge/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/onnx-edge)

## Why you need it

Much vision does not live in the cloud: it sits in a camera, on a drone, in a phone with no signal. There is no PyTorch there, memory is scarce and milliseconds are counted. Getting a model onto it is a job of its own, with its own ways to fail.

## How it works

**ONNX** is a common format: it describes the model as a graph of operations, independent of framework. From there you move to the engine that suits the hardware: ONNX Runtime for CPUs, TensorRT for NVIDIA, OpenVINO for Intel, Core ML for Apple, LiteRT for Android and microcontrollers.

The stages: **export** → **compare** outputs → **optimise** (operation fusion, half precision, int8) → **compare again** on the task metric → **measure** on the real device.

Three details matter when measuring: warm the model up before timing, look at percentiles rather than the mean, include the **whole** path from sensor to result.

## Build it

Export with a variable batch, equivalence test, int8 quantisation with calibration and percentile timing.

```python
import os, time
import numpy as np, torch, onnxruntime as ort
from torch import nn
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
torch.manual_seed(0)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.ReLU())
        self.body = nn.Sequential(c(3, 32), c(32, 64), c(64, 128), c(128, 128))
        self.head = nn.Linear(128, 10)
    def forward(self, images): return self.head(self.body(images).mean((2, 3)))

model = Net().eval(); x = torch.randn(2, 3, 128, 128)
torch.onnx.export(model, (x,), "model.onnx", input_names=["images"], output_names=["logits"],
                  dynamic_shapes={"images": {0: torch.export.Dim("batch")}}, dynamo=True, external_data=False, verbose=False)

def session(path):
    o = ort.SessionOptions(); o.intra_op_num_threads = 2; o.log_severity_level = 3
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
run = lambda s, a: s.run(None, {"images": a})[0]

fp32 = session("model.onnx")
for batch in (1, 5):                                              # try a batch size NOT used at export
    a = torch.randn(batch, 3, 128, 128)
    with torch.inference_mode(): gap = np.abs(model(a).numpy() - run(fp32, a.numpy())).max()
    print(f"batch {batch}: largest difference from PyTorch {gap:.1e}")
    assert gap < 1e-4

class Calibration(CalibrationDataReader):                         # use REAL images in a real project
    def __init__(self, n=50): self.it = iter([{"images": np.random.randn(1, 3, 128, 128).astype(np.float32)} for _ in range(n)])
    def get_next(self): return next(self.it, None)
quantize_static("model.onnx", "int8.onnx", Calibration(), weight_type=QuantType.QInt8, per_channel=True)
int8 = session("int8.onnx")

def latency(s, n=200):
    a = np.random.randn(1, 3, 128, 128).astype(np.float32)
    for _ in range(20): run(s, a)                                 # warm-up: the first runs are not representative
    t = []
    for _ in range(n): t0 = time.perf_counter(); run(s, a); t.append((time.perf_counter() - t0) * 1000)
    return np.percentile(t, [50, 95])

test = np.random.randn(200, 3, 128, 128).astype(np.float32)
agree = (run(fp32, test).argmax(1) == run(int8, test).argmax(1)).mean()
for name, s in {"model.onnx": fp32, "int8.onnx": int8}.items():
    p50, p95 = latency(s); print(f"{name:11s} {os.path.getsize(name) / 1024:5.0f} KB   p50 {p50:.2f} ms   p95 {p95:.2f} ms")
print(f"same top class on {agree:.0%} of random inputs")
```

Here the network is untrained and the inputs are noise, so class agreement is only indicative. On a real model compare the task metric on real images.

Run it: `python learn.py run 25`. On a laptop CPU it prints (times will differ):

```text
batch 1: largest difference from PyTorch 3.7e-09
batch 5: largest difference from PyTorch 7.5e-09
model.onnx    962 KB   p50 0.60 ms   p95 1.37 ms
int8.onnx     259 KB   p50 0.34 ms   p95 0.51 ms
same top class on 100% of random inputs
```

## In production

Decide on hardware **before** choosing the architecture: some operations are not accelerated on certain chips and fall back to CPU, cancelling the gains. Test on the device for at least half an hour: when hot, it slows down. Plan signed remote updates with rollback, and a way to collect (with consent) difficult images.

## Where it breaks

- **Python branches in the model.** A data-dependent `if` may be frozen to the value seen during export.
- **Preprocessing rewritten in C++** with a different resize. It is the commonest cause of "it is worse on the device".
- **Measuring on your laptop.** The ranking of two models can flip on the target chip.

## Exercise: Export with a safety net

An export that succeeds is not an export that works. Write the function you will run before every release: export, reload, compare on batch sizes never seen during export. Then find the slowest stage of the whole pipeline.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 25
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Put a detector on a real device: Raspberry Pi, phone or browser. **Done when** you have a timing table for each stage, from frame to result, and have halved the slowest one.

## Check your understanding

**1. After exporting, what do you check first?**

- **A.** The file size
- **B.** That outputs match the original on real images
- **C.** The layer names

<details>
<summary>Answer</summary>

**B.** An export can succeed and compute something slightly different.

</details>

**2. The model runs in 8 ms but the app does 12 frames per second. Where do you look?**

- **A.** Decoding, preprocessing, NMS and memory copies
- **B.** Add a GPU
- **C.** Retrain

<details>
<summary>Answer</summary>

**A.** At 12 fps each frame costs 83 ms: the model is only a tenth.

</details>

## Go deeper

- [PyTorch: torch.onnx](https://docs.pytorch.org/docs/stable/onnx.html)
- [ONNX Runtime documentation](https://onnxruntime.ai/docs/)
- [Netron: model viewer](https://netron.app/)

---

[← 24. Quantization: the same weights in fewer bits](../24-quantization/README.md) &nbsp;·&nbsp; [26. Real-time video pipelines →](../26-video-pipelines/README.md)
