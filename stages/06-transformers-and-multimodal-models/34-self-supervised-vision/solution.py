"""The pieces of MAE and DINO: reference solution"""
import torch
from torch.nn import functional as F


def random_mask(tokens, ratio, generator=None):
    """tokens (B, N, D). For each image keep int(N * (1 - ratio)) random tokens.

    Return (visible (B, keep, D), mask (B, N) True where hidden, restore (B, N)). restore puts things back:
    concatenating visible tokens and hidden ones, then gathering with restore, gives the original order.
    """
    b, n, d = tokens.shape
    keep = int(n * (1 - ratio))
    order = torch.rand(b, n, generator=generator).argsort(1)
    restore = order.argsort(1)
    visible = tokens.gather(1, order[:, :keep, None].expand(-1, -1, d))
    return visible, restore >= keep, restore


def rebuild(visible, mask_token, restore):
    """Full sequence (B, N, D) in the original order, with mask_token (D,) where tokens were hidden"""
    b, n = restore.shape
    hidden = mask_token.expand(b, n - visible.shape[1], -1)
    full = torch.cat([visible, hidden], 1)
    return full.gather(1, restore[..., None].expand(-1, -1, full.shape[-1]))


@torch.no_grad()
def ema_update(teacher, student, momentum):
    """teacher = momentum * teacher + (1 - momentum) * student, in place, for all parameters.
    Buffers (batch-norm statistics) are copied from the student."""
    for t, s in zip(teacher.parameters(), student.parameters()):
        t.mul_(momentum).add_(s, alpha=1 - momentum)
    for t, s in zip(teacher.buffers(), student.buffers()):
        t.copy_(s)


def knn_accuracy(train_x, train_y, test_x, test_y, k=5):
    """Majority vote of the k nearest training vectors by cosine; ties go to the lowest class number."""
    sims = F.normalize(test_x, dim=1) @ F.normalize(train_x, dim=1).T
    votes = F.one_hot(train_y[sims.topk(k, dim=1).indices], int(train_y.max()) + 1).sum(1)
    best = (votes == votes.max(1, keepdim=True).values).int().argmax(1)
    return (best == test_y).float().mean().item()
