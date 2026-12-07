"""Reputation table, vectorised over several fault settings at once, with intermittent faults.

Same rule as reputation.py: one number per node, a running average of how often its answer matched
the plurality of the nodes that were asked; nodes below half the median are not trusted. No labels.
New here:
  * all S fault settings are processed together (a leading batch dimension), which is ~50x faster;
  * the fault state may change over time (state[s, t, d]), for faults that come and go;
  * distrusted nodes are spot-checked on a random share of images, so a node that recovers is
    trusted again. A spot check costs one node evaluation and never influences the answer.
"""
from __future__ import annotations

from itertools import combinations

import torch
import torch.nn.functional as F

DEV = "cuda"


@torch.no_grad()
def run_fast(clean, fault, y, state, mode, decide, k, eta=0.03, theta=0.5, probe=0.1, batch=50, seed=0):
    """clean, fault: (N, D, C) probabilities; fault is used wherever state is True.
    state: (S, N, D) bool, indexed by position in the stream (constant along N = persistent fault).
    mode: 'none' | 'table' | 'oracle' (oracle knows the true state of every node at every image).
    Returns accuracy (S,), node evaluations per image (S,), final reputation (S, D)."""
    s_n, n, d = state.shape
    c = clean.shape[-1]
    gen = torch.Generator(device=DEV).manual_seed(seed)
    order = torch.randperm(n, device=DEV, generator=gen)
    rep = torch.ones(s_n, d, device=DEV)
    hits = torch.zeros(s_n, device=DEV)
    asked = torch.zeros(s_n, device=DEV)
    for i in range(0, n, batch):
        idx = order[i:i + batch]
        b = len(idx)
        st = state[:, i:i + b]
        p = torch.where(st[..., None], fault[idx][None], clean[idx][None])            # S,b,D,C
        if mode == "table":
            trusted = (rep >= theta * rep.median(dim=1, keepdim=True).values)[:, None].expand(s_n, b, d)
        elif mode == "oracle":
            trusted = ~st
        else:
            trusted = torch.ones(s_n, b, d, dtype=torch.bool, device=DEV)
        if k >= d:
            awake = trusted
        else:
            score = torch.rand(s_n, b, d, device=DEV, generator=gen).masked_fill(~trusted, -1.0)
            awake = torch.zeros(s_n, b, d, dtype=torch.bool, device=DEV).scatter_(2, score.topk(k, dim=2).indices, True)
            awake = awake & (trusted | (trusted.sum(2, keepdim=True) == 0))
        w = awake.float()
        mean = (w[..., None] * p).sum(2) / w.sum(2, keepdim=True).clamp_min(1)
        arg = p.argmax(-1)
        votes = (F.one_hot(arg, c) * awake[..., None]).sum(2)
        pred = mean.argmax(-1) if decide == "mean" else (votes.float() + 0.999 * mean).argmax(-1)
        hits += (pred == y[idx][None]).float().sum(1)
        asked += w.sum((1, 2))
        if mode == "table":
            top_votes, plur = votes.max(-1)
            spot = (~trusted) & (torch.rand(s_n, b, d, device=DEV, generator=gen) < probe)
            asked += spot.float().sum((1, 2))
            seen_mask = (awake | spot) & (top_votes >= 2)[..., None]
            seen = seen_mask.float().sum(1)
            rate = ((arg == plur[..., None]) & seen_mask).float().sum(1) / seen.clamp_min(1)
            a = 1 - (1 - eta) ** seen
            rep = (1 - a) * rep + a * rate
    return hits / n, asked / n, rep


def persistent_state(sets: torch.Tensor, n: int) -> torch.Tensor:
    """sets (S, D) bool -> (S, N, D): the same nodes are faulty for the whole stream."""
    return sets[:, None, :].expand(sets.shape[0], n, sets.shape[1])


def intermittent_state(sets: torch.Tensor, n: int, burst: float, share: float, seed: int) -> torch.Tensor:
    """Each node in `sets` alternates between healthy and faulty as a two-state Markov chain:
    faulty for `burst` images on average, faulty `share` of the time overall."""
    s_n, d = sets.shape
    gen = torch.Generator(device=DEV).manual_seed(seed)
    leave = 1.0 / burst                                  # P(faulty -> healthy)
    enter = min(1.0, leave * share / (1 - share))        # P(healthy -> faulty)
    u = torch.rand(n, s_n, d, device=DEV, generator=gen)
    cur = torch.rand(s_n, d, device=DEV, generator=gen) < share
    out = torch.zeros(n, s_n, d, dtype=torch.bool, device=DEV)
    for t in range(n):
        cur = torch.where(cur, u[t] >= leave, u[t] < enter)
        out[t] = cur
    return (out & sets[None]).permute(1, 0, 2).contiguous()


def all_sets(m: int, d: int = 8) -> torch.Tensor:
    """Every way of choosing m faulty nodes out of d: (C(d, m), d) bool."""
    combos = list(combinations(range(d), m))
    sets = torch.zeros(len(combos), d, dtype=torch.bool)
    for i, chosen in enumerate(combos):
        sets[i, list(chosen)] = True
    return sets.to(DEV)


def random_sets(m: int, count: int, d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    sets = torch.zeros(count, d, dtype=torch.bool)
    for i in range(count):
        sets[i, torch.randperm(d, generator=g)[:m]] = True
    return sets.to(DEV)
