"""The 8 direction modules, evaluated in one forward pass with grouped convolutions.

Each direction is the small CNN of PROPOSAL.md step 3:
    Conv3x3(3->64) -> BN -> ReLU -> ResBlock(64) -> downsample(64->128, stride 2)
    -> ResBlock(128) -> global average pooling -> Linear(128->100)
With groups=8 every direction has its own weights and its own BatchNorm statistics, so the
bank is exactly 8 independent networks.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DirectionBank(nn.Module):
    def __init__(self, num_dir: int = 8, num_classes: int = 100, width: int = 64):
        super().__init__()
        g, w1, w2 = num_dir, width * num_dir, 2 * width * num_dir
        self.num_dir, self.num_classes, self.feat_dim = num_dir, num_classes, 2 * width

        def conv(cin, cout, stride=1):
            return nn.Conv2d(cin, cout, 3, stride=stride, padding=1, groups=g, bias=False)

        self.stem, self.stem_bn = conv(3 * g, w1), nn.BatchNorm2d(w1)
        self.r1a, self.r1a_bn = conv(w1, w1), nn.BatchNorm2d(w1)
        self.r1b, self.r1b_bn = conv(w1, w1), nn.BatchNorm2d(w1)
        self.down, self.down_bn = conv(w1, w2, stride=2), nn.BatchNorm2d(w2)
        self.r2a, self.r2a_bn = conv(w2, w2), nn.BatchNorm2d(w2)
        self.r2b, self.r2b_bn = conv(w2, w2), nn.BatchNorm2d(w2)
        self.head = nn.Conv1d(w2, num_classes * g, 1, groups=g)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        """v: (B, 8, 3, L, L) -> logits (B, 8, num_classes)."""
        b = v.shape[0]
        x = v.reshape(b, -1, v.shape[-2], v.shape[-1]).contiguous(memory_format=torch.channels_last)
        x = F.relu(self.stem_bn(self.stem(x)))
        y = F.relu(self.r1a_bn(self.r1a(x)))
        x = F.relu(x + self.r1b_bn(self.r1b(y)))
        x = F.relu(self.down_bn(self.down(x)))
        y = F.relu(self.r2a_bn(self.r2a(x)))
        x = F.relu(x + self.r2b_bn(self.r2b(y)))
        feat = x.mean(dim=(2, 3))
        return self.head(feat.unsqueeze(-1)).view(b, self.num_dir, self.num_classes)


def params_per_direction(model: DirectionBank) -> int:
    return sum(p.numel() for p in model.parameters()) // model.num_dir


def macs_per_direction(layout: int, width: int = 64, num_classes: int = 100) -> int:
    """Multiply-accumulates of one direction's forward pass (convolutions and the classifier)."""
    hw, hw2 = layout * layout, (layout // 2) * (layout // 2)
    w, w2 = width, 2 * width
    return (
        hw * 3 * 9 * w            # stem
        + 2 * hw * w * 9 * w      # residual block at full resolution
        + hw2 * w * 9 * w2        # stride-2 downsample
        + 2 * hw2 * w2 * 9 * w2   # residual block at half resolution
        + w2 * num_classes        # classifier
    )
