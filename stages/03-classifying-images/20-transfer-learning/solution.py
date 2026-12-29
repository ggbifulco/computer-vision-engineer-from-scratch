"""A different speed for each part of the network: reference solution"""
import torch
from torch import nn


def parameter_groups(stages, lr, decay=0.5, weight_decay=0.05):
    """stages: modules from the input to the head. The last one gets lr, the one before lr * decay, then lr * decay², ...

    Return a list of {"params", "lr", "weight_decay"}: for each stage one group with weight decay for tensors with
    2+ dimensions and one with 0.0 for the others. Skip frozen parameters and empty groups.
    """
    groups = []
    for i, stage in enumerate(stages):
        speed = lr * decay ** (len(stages) - 1 - i)
        params = [p for p in stage.parameters() if p.requires_grad]
        for chosen, wd in (([p for p in params if p.dim() > 1], weight_decay), ([p for p in params if p.dim() <= 1], 0.0)):
            if chosen:
                groups.append({"params": chosen, "lr": speed, "weight_decay": wd})
    return groups


class Frozen(nn.Module):
    """Wraps a backbone so that nothing in it changes, even if someone calls .train() on the whole model."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        for p in backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

    def train(self, mode=True):
        """Like nn.Module.train, but the backbone always stays in evaluation mode. Return self."""
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        """Features, without building a graph"""
        with torch.no_grad():
            return self.backbone(x)
