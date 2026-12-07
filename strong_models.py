"""A bank of 8 independent CIFAR ResNet-18s, evaluated in one forward pass with grouped convolutions.

Each member is the standard CIFAR variant of ResNet-18: Conv3x3(3->64) -> BN -> ReLU, four stages
of two basic blocks with widths 64/128/256/512 and strides 1/2/2/2, global average pooling, Linear.
With groups = number of members, every member has its own weights and its own BatchNorm statistics,
so the bank is exactly 8 independent networks. Every member sees the whole 32x32 image.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

WIDTHS = (1, 2, 4, 8)
STRIDES = (1, 2, 2, 2)


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, g: int):
        super().__init__()
        self.c1 = nn.Conv2d(cin * g, cout * g, 3, stride, 1, groups=g, bias=False)
        self.b1 = nn.BatchNorm2d(cout * g)
        self.c2 = nn.Conv2d(cout * g, cout * g, 3, 1, 1, groups=g, bias=False)
        self.b2 = nn.BatchNorm2d(cout * g)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin * g, cout * g, 1, stride, 0, groups=g, bias=False),
                                       nn.BatchNorm2d(cout * g))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.short is None else self.short(x)))


class ResNetBank(nn.Module):
    def __init__(self, num_members: int = 8, num_classes: int = 100, width: int = 64):
        super().__init__()
        g = num_members
        self.num_dir, self.num_classes, self.width = g, num_classes, width
        self.stem = nn.Conv2d(3 * g, width * g, 3, 1, 1, groups=g, bias=False)
        self.stem_bn = nn.BatchNorm2d(width * g)
        blocks, cin = [], width
        for mult, stride in zip(WIDTHS, STRIDES):
            for b in range(2):
                blocks.append(Block(cin, width * mult, stride if b == 0 else 1, g))
                cin = width * mult
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Conv1d(cin * g, num_classes * g, 1, groups=g)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        """v: (B, G, 3, H, W) -> logits (B, G, num_classes)."""
        b = v.shape[0]
        x = v.reshape(b, -1, v.shape[-2], v.shape[-1]).contiguous(memory_format=torch.channels_last)
        x = F.relu(self.stem_bn(self.stem(x)))
        x = self.blocks(x)
        feat = x.mean(dim=(2, 3))
        return self.head(feat.unsqueeze(-1)).view(b, self.num_dir, self.num_classes)


def params_per_member(model: ResNetBank) -> int:
    return sum(p.numel() for p in model.parameters()) // model.num_dir


def macs_per_member(side: int = 32, width: int = 64, num_classes: int = 100) -> int:
    """Multiply-accumulates of one member's forward pass (convolutions and the classifier)."""
    total, hw, cin = side * side * 3 * 9 * width, side * side, width
    for mult, stride in zip(WIDTHS, STRIDES):
        cout = width * mult
        for b in range(2):
            s = stride if b == 0 else 1
            hw = hw // (s * s)
            total += hw * cin * 9 * cout + hw * cout * 9 * cout
            if s != 1 or cin != cout:
                total += hw * cin * cout
            cin = cout
    return total + cin * num_classes
