"""Export, verify, find the slow stage

Instructions in README.md. Check your work with: python learn.py check 43
"""
import numpy as np
import onnxruntime as ort
import torch


def export(model, example, path):
    """Export in evaluation mode with one input "x" and one output "y", batch size free."""
    raise NotImplementedError("your turn")


def worst_gap(model, path, inputs):
    """Largest absolute difference between model and the ONNX file over a list of input tensors."""
    raise NotImplementedError("your turn")


def bottleneck(timings, warmup=2):
    """timings: dict stage -> list of milliseconds, one per frame. Ignore the first `warmup` frames.

    Return {"stage": slowest by median, "share": its median / sum of the medians, "fps": frames per second if stages run one
    after the other, "fps_parallel": if each stage runs in its own thread (the slowest sets the pace)}.
    """
    raise NotImplementedError("your turn")
