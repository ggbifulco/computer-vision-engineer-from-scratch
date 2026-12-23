"""From GPU to device: ONNX and edge

Exporting, checking equivalence and measuring the latency that matters.
https://futureintelligence.space/academy/paths/computer-vision-engineer/onnx-edge
"""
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
