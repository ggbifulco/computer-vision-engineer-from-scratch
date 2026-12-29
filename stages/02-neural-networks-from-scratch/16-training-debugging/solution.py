"""Three instruments for a network that does not learn: reference solution"""
import torch
from torch import nn


@torch.no_grad()
def dead_units(model, x):
    """For every nn.ReLU, by name: the share of units (last dimension) that output zero for the whole batch.

    Use forward hooks and remove them all, even if the forward pass fails.
    """
    report, hooks = {}, []

    def watch(name):
        def hook(module, inputs, out):
            report[name] = (out.reshape(-1, out.shape[-1]) == 0).all(0).float().mean().item()
        return hook
    try:
        for name, module in model.named_modules():
            if isinstance(module, nn.ReLU):
                hooks.append(module.register_forward_hook(watch(name)))
        model(x)
    finally:
        for h in hooks:
            h.remove()
    return report


def update_ratios(model, lr):
    """After backward: name -> lr * |grad| / |weight| for parameters with 2+ dimensions and a gradient.
    About 1e-3 is healthy."""
    return {n: (lr * p.grad.norm() / (p.norm() + 1e-12)).item()
            for n, p in model.named_parameters() if p.dim() > 1 and p.grad is not None}


def disconnected(model, loss):
    """Sorted names of trainable parameters that do not influence loss (no gradient, or exactly zero everywhere).
    Must leave every .grad as it was."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True, retain_graph=True)
    return sorted(n for (n, _), g in zip(named, grads) if g is None or not g.any())
