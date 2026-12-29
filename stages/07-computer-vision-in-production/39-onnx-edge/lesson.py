"""From laptop to device: ONNX, TensorRT and int8

The model works on your computer, but it has to run in a camera. You export it, find out why a different resize ruins everything, shrink it to a quarter and find what really slows it down.
https://futureintelligence.space/academy/paths/computer-vision-engineer/onnx-edge
"""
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

stages = {"decode": 14.0, "resize": 6.0, "network": 9.0, "boxes": 3.0, "send": 2.0}   # ms

def speed(stages):
    in_line, in_parallel = sum(stages.values()), max(stages.values())
    return f"{1000 / in_line:.0f} photos/s in line, {1000 / in_parallel:.0f} in parallel"

print("today:                ", speed(stages))
print("network twice as fast:", speed({**stages, "network": 4.5}))
print("decode twice as fast: ", speed({**stages, "decode": 7.0}))
