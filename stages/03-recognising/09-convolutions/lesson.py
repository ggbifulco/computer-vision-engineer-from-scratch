"""Convolutions and receptive field

Sharing weights across space, and working out how much each neuron sees.
https://futureintelligence.space/academy/paths/computer-vision-engineer/convolutions
"""
import numpy as np, torch
from torch import nn
torch.manual_seed(0)

def conv2d(x, w, b, stride=1, pad=0):
    """x (Cin, H, W), w (Cout, Cin, k, k) -> (Cout, H', W')"""
    k = w.shape[-1]
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))[:, ::stride, ::stride]
    return np.einsum("chwij,ocij->ohw", win, w) + b[:, None, None]

layer = nn.Conv2d(3, 8, 3, stride=2, padding=1)
x = torch.randn(3, 32, 32)
mine = conv2d(x.numpy(), layer.weight.detach().numpy(), layer.bias.detach().numpy(), stride=2, pad=1)
assert np.allclose(mine, layer(x[None])[0].detach().numpy(), atol=1e-5)
print("matches PyTorch, output", mine.shape, "parameters", sum(p.numel() for p in layer.parameters()))
print("dense layer with the same output size:", 3 * 32 * 32 * mine.size)

def receptive_field(layers):                      # list of (kernel, stride)
    rf, jump = 1, 1
    for k, s in layers: rf += (k - 1) * jump; jump *= s
    return rf

specs = {"3 plain convs": [(3, 1)] * 3, "with two strides": [(3, 1), (3, 2), (3, 1), (3, 2), (3, 1)]}
for name, spec in specs.items():
    net = nn.Sequential(*[nn.Conv2d(1, 1, k, s, k // 2, bias=False) for k, s in spec])
    for p in net.parameters(): nn.init.ones_(p)
    img = torch.zeros(1, 1, 65, 65, requires_grad=True)
    out = net(img); out[0, 0, out.shape[2] // 2, out.shape[3] // 2].backward()   # which pixels matter?
    measured = int((img.grad[0, 0].abs().sum(0) > 0).sum())
    print(f"{name:17s} formula {receptive_field(spec)}, measured {measured}")
