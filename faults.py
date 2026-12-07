"""Silent faults and local corruption (PROPOSAL.md step 4).

All faults are silent: nothing here tells the system which module is affected.
F1 input zeroed, F2 input noise, F4 weight perturbation and F5 local occlusion need a
network forward pass and are produced by cache_logits.py with the helpers below.
F3 output saturation is synthesised directly on the probabilities.
"""
from __future__ import annotations

import copy

import torch

from data import view_boxes


def perturbed_copy(model, sigma: float = 1.0, seed: int = 0):
    """F4: every parameter p of every direction becomes p + sigma * |p| * N(0, 1)."""
    bad = copy.deepcopy(model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for p in bad.parameters():
            noise = torch.randn(p.shape, generator=gen).to(p.device, p.dtype)
            p.add_(sigma * p.abs() * noise)
    return bad


def occlude(x_norm: torch.Tensor, size: int, content: str, pos: torch.Tensor, gen: torch.Generator):
    """F5: paint a size x size patch at top-left `pos` (N, 2: row, col) of each normalised image.

    content "zero" writes 0 in normalised space (the dataset-mean colour); "noise" writes N(0, 1).
    """
    n, dev = x_norm.shape[0], x_norm.device
    ar = torch.arange(32, device=dev)[None, :]
    in_r = (ar >= pos[:, :1]) & (ar < pos[:, :1] + size)
    in_c = (ar >= pos[:, 1:]) & (ar < pos[:, 1:] + size)
    mask = in_r[:, None, :, None] & in_c[:, None, None, :]
    if content == "zero":
        fill = torch.zeros_like(x_norm)
    elif content == "noise":
        fill = torch.randn(x_norm.shape, device=dev, generator=gen)
    else:
        raise ValueError(content)
    return torch.where(mask, fill, x_norm)


def occlusion_hits(layout: int, size: int, pos: torch.Tensor) -> torch.Tensor:
    """(N, 8) bool: which directions have the patch inside their view."""
    oy, ox = pos[:, 0], pos[:, 1]
    cols = []
    for top, left, bottom, right in view_boxes(layout):
        cols.append((oy < bottom) & (oy + size > top) & (ox < right) & (ox + size > left))
    return torch.stack(cols, dim=1)


def saturated_probs(n: int, num_dir: int, num_classes: int, gen: torch.Generator, device, p_top: float = 0.99):
    """F3: each (sample, module) puts p_top on one uniformly random class, the rest spread evenly."""
    j = torch.randint(0, num_classes, (n, num_dir), device=device, generator=gen)
    p = torch.full((n, num_dir, num_classes), (1 - p_top) / (num_classes - 1), device=device)
    p.scatter_(2, j[..., None], p_top)
    return p


def choose_faulty(n: int, num_dir: int, m: int, gen: torch.Generator, device) -> torch.Tensor:
    """(N, 8) bool mask with exactly m faulty directions per sample, chosen uniformly."""
    order = torch.rand(n, num_dir, device=device, generator=gen).argsort(1)
    mask = torch.zeros(n, num_dir, dtype=torch.bool, device=device)
    mask.scatter_(1, order[:, :m], True)
    return mask
