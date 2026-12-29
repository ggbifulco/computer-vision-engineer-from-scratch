"""The pieces of MAE and DINO

Instructions in README.md. Check your work with: python learn.py check 38
"""
import torch
from torch.nn import functional as F


def random_mask(tokens, ratio, generator=None):
    """tokens (B, N, D). For each image keep int(N * (1 - ratio)) random tokens.

    Return (visible (B, keep, D), mask (B, N) True where hidden, restore (B, N)). restore puts things back:
    concatenating visible tokens and hidden ones, then gathering with restore, gives the original order.
    """
    raise NotImplementedError("your turn")


def rebuild(visible, mask_token, restore):
    """Full sequence (B, N, D) in the original order, with mask_token (D,) where tokens were hidden"""
    raise NotImplementedError("your turn")


@torch.no_grad()
def ema_update(teacher, student, momentum):
    """teacher = momentum * teacher + (1 - momentum) * student, in place, for all parameters.
    Buffers (batch-norm statistics) are copied from the student."""
    raise NotImplementedError("your turn")


def knn_accuracy(train_x, train_y, test_x, test_y, k=5):
    """Majority vote of the k nearest training vectors by cosine; ties go to the lowest class number."""
    raise NotImplementedError("your turn")
