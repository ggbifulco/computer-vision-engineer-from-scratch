"""Fuse batch norm into the convolution: reference solution"""
import torch
from torch import nn


@torch.no_grad()
def fuse(conv, bn):
    """New nn.Conv2d (with bias) equal to bn(conv(x)) in evaluation mode. Don't modify the originals.

    bn(y) = gamma * (y - mean) / sqrt(var + eps) + beta, with running statistics. Keep stride, padding,
    dilation and groups.
    """
    out = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                    conv.dilation, conv.groups, bias=True, dtype=conv.weight.dtype)
    k = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.bias)
    out.weight.copy_(conv.weight * k[:, None, None, None])
    out.bias.copy_((bias - bn.running_mean) * k + bn.bias)
    return out


def fuse_all(model):
    """In every nn.Sequential inside model, replace each Conv2d immediately followed by a BatchNorm2d with
    their fusion and put nn.Identity() in place of the BatchNorm2d. Return the number of fusions."""
    n = 0
    for seq in [m for m in model.modules() if isinstance(m, nn.Sequential)]:
        for i in range(len(seq) - 1):
            if isinstance(seq[i], nn.Conv2d) and isinstance(seq[i + 1], nn.BatchNorm2d):
                seq[i], seq[i + 1] = fuse(seq[i], seq[i + 1]), nn.Identity()
                n += 1
    return n


def stage_plan(widths, blocks, stem=64):
    """Blocks of a ResNet with basic blocks: list of dicts {"cin", "cout", "stride", "projection"}.

    The first block of each stage except the first has stride 2. A projection (1 x 1 convolution on the shortcut)
    is needed only when stride or channels change.
    """
    plan, cin = [], stem
    for s, (width, n) in enumerate(zip(widths, blocks)):
        for b in range(n):
            stride = 2 if s > 0 and b == 0 else 1
            plan.append({"cin": cin, "cout": width, "stride": stride, "projection": stride != 1 or cin != width})
            cin = width
    return plan
