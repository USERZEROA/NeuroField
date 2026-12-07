"""Stopping signals, decision rules and accuracy/cost curves (PROPOSAL.md step 5.2 and 5.3).

Everything works on per-module probabilities probs (N, 8, C) for one condition, plus R random
wake orders per sample. A prefix of length k = 3..8 is the first k modules of an order.

Stopping scores (higher = more ready to stop), each shaped (N, R, 6) for k = 3..8:
    S1  conf      max of the mean probability (v1's A and B)
    S2  votes     number of votes of the leading class
    S3  -jsd      negative Jensen-Shannon divergence between the awake modules
    S4  poe       max of the normalised product of the awake modules' probabilities
    S5  learned   output of a small MLP on [S1, margin, votes / k, jsd, mean entropy, k / 8]
Decision rules:
    D1  argmax of the mean probability
    D2  plurality of hard votes, ties broken by the mean probability
"""
from __future__ import annotations

import torch
import torch.nn as nn

K_MIN, K_MAX = 3, 8
KS = list(range(K_MIN, K_MAX + 1))
XS = (3.5, 4.0, 4.5, 5.0)  # average wake counts at which rules are compared (same as the toy model)
EPS = 1e-12


def make_orders(n: int, repeats: int, num_dir: int, gen: torch.Generator, device) -> torch.Tensor:
    """(N, R, 8) independent random permutations."""
    return torch.rand(n, repeats, num_dir, device=device, generator=gen).argsort(-1)


def prefix_stats(probs: torch.Tensor, y: torch.Tensor, orders: torch.Tensor) -> dict:
    n, d, c = probs.shape
    r = orders.shape[1]
    p = probs[:, None].expand(n, r, d, c).gather(2, orders[..., None].expand(n, r, d, c))
    k = torch.arange(1, d + 1, device=probs.device, dtype=probs.dtype).view(1, 1, d)
    logp = p.clamp_min(EPS).log()
    mean = p.cumsum(2) / k[..., None]
    top2 = mean.topk(2, dim=-1)
    conf, dec_mean = top2.values[..., 0], top2.indices[..., 0]
    margin = conf - top2.values[..., 1]
    mean_ent = (-(p * logp).sum(-1)).cumsum(2) / k
    ent_mean = -(mean * mean.clamp_min(EPS).log()).sum(-1)
    jsd = (ent_mean - mean_ent).clamp_min(0)
    votes = torch.nn.functional.one_hot(p.argmax(-1), c).cumsum(2)
    top_votes = votes.max(-1).values
    dec_vote = (votes.to(probs.dtype) + 0.999 * mean).argmax(-1)  # mean < 1 only breaks ties
    poe = logp.cumsum(2).log_softmax(-1)
    poe_max, dec_poe = poe.max(-1)
    yy = y.view(n, 1, 1)
    sl = slice(K_MIN - 1, K_MAX)
    kk = k.expand(n, r, d)
    return {
        "conf": conf[..., sl], "margin": margin[..., sl], "jsd": jsd[..., sl], "mean_ent": mean_ent[..., sl],
        "votes": top_votes[..., sl].to(probs.dtype), "poe": poe_max[..., sl].exp(), "k": kk[..., sl],
        "dec_mean": dec_mean[..., sl], "dec_vote": dec_vote[..., sl],
        "ok_mean": (dec_mean == yy)[..., sl], "ok_vote": (dec_vote == yy)[..., sl], "ok_poe": (dec_poe == yy)[..., sl],
    }


def features(st: dict) -> torch.Tensor:
    """(N, R, 6, F) inputs of the learned stopping rule."""
    return torch.stack([st["conf"], st["margin"], st["votes"] / st["k"], st["jsd"], st["mean_ent"], st["k"] / K_MAX], -1)


def stop_matrices(score: torch.Tensor, ok: torch.Tensor, thresholds: torch.Tensor):
    """Stop at the first k with score >= threshold (k = 8 always stops).

    Returns per-sample cost (N, M) and accuracy (N, M), averaged over the R wake orders.
    """
    ge = score[..., None] >= thresholds.view(1, 1, 1, -1)
    ge[:, :, -1, :] = True
    j = ge.to(torch.uint8).argmax(dim=2)
    cost = (K_MIN + j).to(torch.float32).mean(1)
    acc = ok.to(torch.float32).gather(2, j).mean(1)
    return cost, acc


def quantile_thresholds(score: torch.Tensor, m: int = 80) -> torch.Tensor:
    """Thresholds at evenly spaced quantiles of the pooled scores, plus 'always' and 'never'."""
    flat = score[..., :-1].reshape(-1).float()
    if flat.numel() > 2_000_000:
        flat = flat[torch.randperm(flat.numel(), device=flat.device)[:2_000_000]]
    q = torch.quantile(flat, torch.linspace(0, 1, m, device=flat.device))
    lo = torch.tensor([-float("inf")], device=flat.device)
    hi = torch.tensor([float("inf")], device=flat.device)
    return torch.cat([lo, q.unique(), hi])


def fixed_matrices(ok: torch.Tensor):
    """Always wake exactly k modules: per-sample cost (N, 6) and accuracy (N, 6)."""
    n = ok.shape[0]
    cost = torch.tensor(KS, dtype=torch.float32, device=ok.device).expand(n, len(KS)).clone()
    return cost, ok.to(torch.float32).mean(1)


def acc_at(cost: torch.Tensor, acc: torch.Tensor, xs=XS) -> torch.Tensor:
    """Accuracy at the given average costs, by linear interpolation along the curve.

    cost, acc: (..., M) curve points (any order). Returns (..., len(xs)).
    """
    order = cost.argsort(-1)
    cs, as_ = cost.gather(-1, order), acc.gather(-1, order)
    out = []
    for x in xs:
        xv = torch.full_like(cs[..., :1], x)
        hi = torch.searchsorted(cs.contiguous(), xv).clamp(1, cs.shape[-1] - 1)
        lo = hi - 1
        c0, c1, a0, a1 = cs.gather(-1, lo), cs.gather(-1, hi), as_.gather(-1, lo), as_.gather(-1, hi)
        w = ((xv - c0) / (c1 - c0).clamp_min(1e-9)).clamp(0, 1)
        out.append((a0 + w * (a1 - a0)).squeeze(-1))
    return torch.stack(out, -1)


def curve(cost_i: torch.Tensor, acc_i: torch.Tensor):
    """Mean curve over samples: (M,) cost and (M,) accuracy."""
    return cost_i.mean(0), acc_i.mean(0)


def bootstrap_gap(a: tuple, b: tuple, n_boot: int = 300, seed: int = 0, xs=XS):
    """Mean over xs of accuracy(rule a) - accuracy(rule b), with a paired bootstrap 95% interval.

    a, b: (cost_i, acc_i) per-sample matrices of the two rules on the same samples.
    """
    n = a[0].shape[0]
    gen = torch.Generator(device=a[0].device).manual_seed(seed)
    idx = torch.randint(0, n, (n_boot, n), device=a[0].device, generator=gen)
    w = torch.zeros(n_boot, n, device=a[0].device).scatter_add_(1, idx, torch.ones(n_boot, n, device=a[0].device)) / n

    def at(rule, weights):
        return acc_at(weights @ rule[0], weights @ rule[1], xs=xs).mean(-1)

    full = torch.full((1, n), 1.0 / n, device=a[0].device)
    point = (at(a, full) - at(b, full)).item()
    boot = at(a, w) - at(b, w)
    lo, hi = torch.quantile(boot, torch.tensor([0.025, 0.975], device=boot.device)).tolist()
    return {"gap_pp": 100 * point, "lo_pp": 100 * lo, "hi_pp": 100 * hi}


def oracle_points(st: dict) -> dict:
    """Two reference points for decision rule D1.

    stability: stop at the first k whose answer equals the k = 8 answer (same accuracy as all 8).
    correct:   stop at the first k whose answer is correct; if none is, stop at k = 3.
    """
    same = st["dec_mean"] == st["dec_mean"][..., -1:]
    j = same.to(torch.uint8).argmax(-1)
    stab = {"cost": (K_MIN + j).float().mean().item(), "acc": st["ok_mean"][..., -1].float().mean().item()}
    ok = st["ok_mean"]
    any_ok = ok.any(-1)
    j2 = torch.where(any_ok, ok.to(torch.uint8).argmax(-1), torch.zeros_like(j))
    corr = {"cost": (K_MIN + j2).float().mean().item(), "acc": any_ok.float().mean().item()}
    return {"stability": stab, "correct": corr}


# ---------- calibration ----------

def fit_temperatures(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """One temperature per direction, minimising validation NLL by grid search. logits (N, 8, C)."""
    grid = torch.linspace(0.25, 6.0, 231, device=logits.device)
    out = []
    for d in range(logits.shape[1]):
        z = logits[:, d]
        nll = torch.stack([torch.nn.functional.cross_entropy(z / t, y) for t in grid])
        out.append(grid[nll.argmin()])
    return torch.stack(out)


def ece(p_max: torch.Tensor, correct: torch.Tensor, bins: int = 15) -> float:
    edges = torch.linspace(0, 1, bins + 1, device=p_max.device)
    total, n = 0.0, p_max.numel()
    for i in range(bins):
        m = (p_max > edges[i]) & (p_max <= edges[i + 1])
        if m.any():
            total += m.sum().item() / n * abs(p_max[m].mean().item() - correct[m].float().mean().item())
    return total


# ---------- S5: learned stopping rule ----------

class StopNet(nn.Module):
    def __init__(self, n_feat: int = 6, hidden: int = 32):
        super().__init__()
        self.register_buffer("mu", torch.zeros(n_feat))
        self.register_buffer("sd", torch.ones(n_feat))
        self.net = nn.Sequential(nn.Linear(n_feat, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd).squeeze(-1)


def train_stopnet(x: torch.Tensor, t: torch.Tensor, epochs: int = 12, batch: int = 8192, seed: int = 0) -> StopNet:
    """x (M, F) features at k = 3..7, t (M,) 1 if the current D1 answer equals the k = 8 answer."""
    torch.manual_seed(seed)
    net = StopNet(x.shape[1]).to(x.device)
    net.mu.copy_(x.mean(0))
    net.sd.copy_(x.std(0).clamp_min(1e-6))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    t = t.float()
    for _ in range(epochs):
        perm = torch.randperm(len(x), device=x.device, generator=gen)
        for i in range(0, len(x), batch):
            idx = perm[i:i + batch]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x[idx]), t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def stopnet_score(net: StopNet, st: dict) -> torch.Tensor:
    f = features(st)
    return torch.sigmoid(net(f.reshape(-1, f.shape[-1]))).view(f.shape[:-1])
