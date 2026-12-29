"""Export, verify, find the slow stage: reference solution"""
import numpy as np
import onnxruntime as ort
import torch


def export(model, example, path):
    """Export in evaluation mode with one input "x" and one output "y", batch size free."""
    torch.onnx.export(model.eval(), (example,), str(path), input_names=["x"], output_names=["y"], dynamo=True,
                      dynamic_shapes=({0: torch.export.Dim("batch")},), external_data=False, verbose=False)


def worst_gap(model, path, inputs):
    """Largest absolute difference between model and the ONNX file over a list of input tensors."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    gaps = []
    with torch.inference_mode():
        for x in inputs:
            theirs = session.run(None, {session.get_inputs()[0].name: x.numpy()})[0]
            gaps.append(np.abs(model(x).numpy() - theirs).max())
    return float(max(gaps))


def bottleneck(timings, warmup=2):
    """timings: dict stage -> list of milliseconds, one per frame. Ignore the first `warmup` frames.

    Return {"stage": slowest by median, "share": its median / sum of the medians, "fps": frames per second if stages run one
    after the other, "fps_parallel": if each stage runs in its own thread (the slowest sets the pace)}.
    """
    median = {k: float(np.median(v[warmup:])) for k, v in timings.items()}
    slowest, total = max(median, key=median.get), sum(median.values())
    return {"stage": slowest, "share": median[slowest] / total, "fps": 1000 / total, "fps_parallel": 1000 / median[slowest]}
