"""Training-only augmentation, applied to whole batches on the GPU.

Hue is left alone on purpose: the colour of a traffic light carries meaning.
"""
import math

import torch
import torch.nn.functional as F


def augment(x):
    """x: float batch (N, 3, H, W) scaled to [-1, 1]."""
    n, dev = len(x), x.device
    rand = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)
    # Geometry: horizontal flip, rotation up to 8 degrees, zoom and shift up to 10%
    angle, zoom = rand(-8, 8) * math.pi / 180, rand(0.9, 1.1)
    flip = torch.where(rand(0, 1) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    theta = torch.stack([torch.stack([cos * flip, -sin, rand(-0.1, 0.1)], 1),
                         torch.stack([sin * flip, cos, rand(-0.1, 0.1)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False),
                      padding_mode="border", align_corners=False)
    x = (x + 1) / 2
    # Brightness and contrast for every crop
    view = lambda v: v.view(n, 1, 1, 1)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = ((x - mean) * view(rand(0.8, 1.2)) + mean) * view(rand(0.8, 1.2))
    # Low light for 30% of crops: darker, with sensor noise
    dark = view((rand(0, 1) < 0.3).float())
    noisy = x * view(rand(0.25, 0.7)) + torch.randn_like(x) * view(rand(0.01, 0.05))
    x = dark * noisy + (1 - dark) * x
    return x.clamp(0, 1) * 2 - 1
