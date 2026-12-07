"""CIFAR-100 loading, the fixed train/val split, GPU-side augmentation, and view extraction.

The whole dataset lives on the GPU as uint8, so there is no DataLoader (and no Windows
worker-process issue). Augmentation is applied to the full 32x32 image first; the 8 views
are cut from the augmented image, so all directions see the same augmented picture.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)
NUM_DIR = 8
NUM_CLASSES = 100
DIRECTIONS = ["左上", "上", "右上", "左", "右", "左下", "下", "右下"]
# (row, col) of each direction in the 3x3 arrangement; the centre cell (1, 1) is unused
CELLS = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)]


def offsets(layout: int) -> list[int]:
    """Top-left offsets of the three rows/columns of views for a view side length `layout`."""
    if not (8 <= layout <= 32) or (32 - layout) % 2:
        raise ValueError(f"layout must be an even side length in [8, 32], got {layout}")
    return [0, (32 - layout) // 2, 32 - layout]


def load_cifar100(root: str = "data", device: str = "cuda", split_seed: int = 0, val_size: int = 5000):
    """Returns {"train" | "val" | "test": (uint8 images N x 3 x 32 x 32, int64 labels)} on `device`.

    The 5k validation images are split off the 50k training set with a fixed seed.
    """
    from torchvision.datasets import CIFAR100

    tr = CIFAR100(root=root, train=True, download=True)
    te = CIFAR100(root=root, train=False, download=True)
    xtr = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous()
    ytr = torch.tensor(tr.targets, dtype=torch.long)
    xte = torch.from_numpy(te.data).permute(0, 3, 1, 2).contiguous()
    yte = torch.tensor(te.targets, dtype=torch.long)
    perm = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(split_seed))
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    splits = {
        "train": (xtr[train_idx], ytr[train_idx]),
        "val": (xtr[val_idx], ytr[val_idx]),
        "test": (xte, yte),
    }
    return {k: (x.to(device), y.to(device)) for k, (x, y) in splits.items()}


def normalize(x_uint8: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(MEAN, device=x_uint8.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x_uint8.device).view(1, 3, 1, 1)
    return (x_uint8.float() / 255.0 - mean) / std


def augment(x_uint8: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Per-sample random crop (black padding of 4) and horizontal flip, on the GPU."""
    b, dev = x_uint8.shape[0], x_uint8.device
    xp = F.pad(x_uint8, (4, 4, 4, 4))
    dy = torch.randint(0, 9, (b,), device=dev, generator=gen)
    dx = torch.randint(0, 9, (b,), device=dev, generator=gen)
    flip = torch.rand(b, device=dev, generator=gen) < 0.5
    ar = torch.arange(32, device=dev)
    rows = dy[:, None] + ar[None, :]
    cols = dx[:, None] + ar[None, :]
    cols = torch.where(flip[:, None], cols.flip(1), cols)
    bi = torch.arange(b, device=dev)[:, None, None, None]
    ci = torch.arange(3, device=dev)[None, :, None, None]
    return xp[bi, ci, rows[:, None, :, None], cols[:, None, None, :]]


def views(x: torch.Tensor, layout: int) -> torch.Tensor:
    """(B, 3, 32, 32) -> (B, 8, 3, L, L): one L x L crop per direction, in DIRECTIONS order."""
    o = offsets(layout)
    return torch.stack([x[:, :, o[r]:o[r] + layout, o[c]:o[c] + layout] for r, c in CELLS], dim=1)


def view_boxes(layout: int) -> list[tuple[int, int, int, int]]:
    """(top, left, bottom, right) of each direction's view, half-open, in DIRECTIONS order."""
    o = offsets(layout)
    return [(o[r], o[c], o[r] + layout, o[c] + layout) for r, c in CELLS]
