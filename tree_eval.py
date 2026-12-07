"""Compare growth rules on a frozen tree (report/tree_plan.md).

    python tree_eval.py --run results/grow_tree_s0

Every node's output is computed once per image. A growth rule then only chooses WHICH nodes
exist, so all rules are compared on the same frozen network. Writes <run>/tree_eval.json and
<run>/tree_examples.json. The learned rule is fitted on the validation split and every number
reported here is from the test split.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import signals as S
from data import NUM_CLASSES, load_cifar100, normalize
from tree import LEVEL, N_NODES, NODE_MACS, PARENT, build

DEV = "cuda"
BUDGETS = (3.0, 5.0, 8.0, 11.0)         # average node counts at which rules are compared
PAIRS = [(PARENT[c], c) for c in range(1, N_NODES)]   # (parent, child), 20 of them
CHAIN = torch.zeros(N_NODES, N_NODES, dtype=torch.bool)
for _n in range(N_NODES):
    _a = _n
    while _a >= 0:
        CHAIN[_n, _a] = True
        _a = PARENT[_a]


@torch.no_grad()
def node_outputs(model, x_u8, batch=1000):
    model.eval()
    hs, zs = [], []
    for i in range(0, len(x_u8), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, z = model.nodes(normalize(x_u8[i:i + batch]))
        hs.append(h.float())
        zs.append(z.float())
    return torch.cat(hs), torch.cat(zs)


@torch.no_grad()
def agg(model, h, z, mask, batch=2000):
    """mask (N,21) bool -> logits (N,C)."""
    out = []
    for i in range(0, len(h), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model.aggregate(h[i:i + batch], z[i:i + batch], mask[i:i + batch, None])[:, 0].float())
    return torch.cat(out)


def stats(logits):
    p = logits.softmax(-1)
    top2 = p.topk(2, dim=-1).values
    ent = -(p * p.clamp_min(1e-12).log()).sum(-1) / torch.log(torch.tensor(float(NUM_CLASSES)))
    return torch.stack([top2[:, 0], ent, top2[:, 0] - top2[:, 1]], 1)


def pair_data(model, h, z, y):
    """For each (parent, child): the parent's own knowledge and the true gain of adding the child.

    features (N,20,F): parent state, which quadrant the child is, parent level, and how sure the
    parent's chain already is. gain (N,20): drop in cross-entropy when the child is added to the
    parent's chain (root ... parent).
    """
    n = len(h)
    chain = CHAIN.to(DEV)
    before = {p: agg(model, h, z, chain[p].expand(n, N_NODES)) for p in sorted({p for p, _ in PAIRS})}
    feats, gains = [], []
    for p, c in PAIRS:
        m = chain[p].clone()
        m[c] = True
        after = agg(model, h, z, m.expand(n, N_NODES))
        slot = F.one_hot(torch.full((n,), (c - 1) % 4, device=DEV), 4).float()
        lev = torch.full((n, 1), float(LEVEL[p]), device=DEV)
        feats.append(torch.cat([h[:, p], slot, lev, stats(before[p])], 1))
        gains.append(F.cross_entropy(before[p], y, reduction="none") - F.cross_entropy(after, y, reduction="none"))
    conf = {p: before[p].softmax(-1).max(-1).values for p in before}
    return torch.stack(feats, 1), torch.stack(gains, 1), conf


class GainNet(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.register_buffer("mu", torch.zeros(n_feat))
        self.register_buffer("sd", torch.ones(n_feat))
        self.net = nn.Sequential(nn.Linear(n_feat, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd).squeeze(-1)


def train_gainnet(x, t, epochs=40, batch=4096, seed=0):
    torch.manual_seed(seed)
    net = GainNet(x.shape[1]).to(DEV)
    net.mu.copy_(x.mean(0))
    net.sd.copy_(x.std(0).clamp_min(1e-6))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    t = t.clamp(-3, 3)
    for _ in range(epochs):
        perm = torch.randperm(len(x), device=DEV, generator=gen)
        for i in range(0, len(x), batch):
            idx = perm[i:i + batch]
            loss = F.smooth_l1_loss(net(x[idx]), t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()


def masks_from_scores(score, thr, depth2=True):
    """Grow wherever a child's score exceeds thr. score (N,20), thr scalar -> mask (N,21)."""
    m1 = score[:, :4] > thr
    m2 = (score[:, 4:] > thr) & m1.repeat_interleave(4, dim=1)
    if not depth2:
        m2 = torch.zeros_like(m2)
    return torch.cat([torch.ones(len(score), 1, dtype=torch.bool, device=score.device), m1, m2], 1)


def masks_from_conf(conf, tau):
    """Expand all four children of every node whose chain is less sure than tau."""
    m1 = (conf[0] < tau)[:, None].expand(-1, 4)
    m2 = torch.stack([conf[1 + q] < tau for q in range(4)], 1).repeat_interleave(4, dim=1) & m1.repeat_interleave(4, dim=1)
    return torch.cat([torch.ones(len(m1), 1, dtype=torch.bool, device=m1.device), m1, m2], 1)


def masks_from_disagreement(z, tau):
    """Always open the first level, then grow under a first-level node whose own answer differs
    from the answer of the five nodes together (KL divergence above tau). The 'wake on disagreement'
    rule of the original proposal, applied to growth."""
    n = len(z)
    own = z[:, 1:5].log_softmax(-1)                                   # (N,4,C)
    joint = z[:, :5].mean(1, keepdim=True).log_softmax(-1)             # (N,1,C)
    kl = (own.exp() * (own - joint)).sum(-1)                           # (N,4)
    m2 = (kl > tau).repeat_interleave(4, dim=1)
    return torch.cat([torch.ones(n, 5, dtype=torch.bool, device=z.device), m2], 1), kl


def random_mask(n, p, gen):
    m1 = torch.rand(n, 4, device=DEV, generator=gen) < p
    m2 = (torch.rand(n, 16, device=DEV, generator=gen) < p) & m1.repeat_interleave(4, dim=1)
    return torch.cat([torch.ones(n, 1, dtype=torch.bool, device=DEV), m1, m2], 1)


def run_policy(model, h, z, y, mask_list):
    """mask_list: list of (N,21) masks (one per threshold). Returns per-sample cost and accuracy (N,M)."""
    cost = torch.stack([m.sum(1).float() for m in mask_list], 1)
    ok = torch.stack([(agg(model, h, z, m).argmax(-1) == y).float() for m in mask_list], 1)
    return cost, ok


def oracle_curve(z, y):
    """Hindsight upper bound for mean aggregation: add, one at a time, the allowed child that most
    raises the true class's log-probability. Returns accuracy after 1..21 nodes."""
    n = len(z)
    parent = torch.tensor(PARENT, device=DEV)
    mask = torch.zeros(n, N_NODES, dtype=torch.bool, device=DEV)
    mask[:, 0] = True
    total = z[:, 0].clone()
    accs = [(total.argmax(-1) == y).float().mean().item()]
    for k in range(1, N_NODES):
        cand = (~mask) & mask[:, parent.clamp_min(0)]
        cand[:, 0] = False
        trial = (total[:, None] + z) / (k + 1)                                   # mean if node j were added
        gain = trial.log_softmax(-1).gather(2, y.view(n, 1, 1).expand(n, N_NODES, 1)).squeeze(-1)
        gain = gain.masked_fill(~cand, -float("inf"))
        j = gain.argmax(1)
        mask[torch.arange(n, device=DEV), j] = True
        total = total + z[torch.arange(n, device=DEV), j]
        accs.append(((total / (k + 1)).argmax(-1) == y).float().mean().item())
    return accs


def png_b64(img_u8):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img_u8.permute(1, 2, 0).cpu().numpy()).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    ckpt = torch.load(run / "ckpt.pt", map_location=DEV, weights_only=True)
    variant = ckpt["variant"]
    model = build(variant).to(DEV).to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model"])
    model.eval()
    is_mean = model.agg == "sum"

    data = load_cifar100(device=DEV)
    (xv, yv), (xt, yt) = data["val"], data["test"]
    hv, zv = node_outputs(model, xv)
    ht, zt = node_outputs(model, xt)
    n = len(yt)

    # the learned rule: each parent scores each of its possible children from its own state
    fv, gv, _ = pair_data(model, hv, zv, yv)
    net = train_gainnet(fv.reshape(-1, fv.shape[-1]), gv.reshape(-1))
    ft, gt, conf_t = pair_data(model, ht, zt, yt)
    with torch.no_grad():
        score = net(ft.reshape(-1, ft.shape[-1])).view(n, len(PAIRS))
    corr = torch.corrcoef(torch.stack([score.reshape(-1), gt.reshape(-1).clamp(-3, 3)]))[0, 1].item()

    thr = torch.cat([torch.tensor([float("inf")], device=DEV),
                     torch.quantile(score.reshape(-1), torch.linspace(1, 0, 40, device=DEV)),
                     torch.tensor([-float("inf")], device=DEV)])
    gen = torch.Generator(device=DEV).manual_seed(7)
    policies = {
        "learned": run_policy(model, ht, zt, yt, [masks_from_scores(score, t) for t in thr]),
        "learned_depth1": run_policy(model, ht, zt, yt, [masks_from_scores(score, t, depth2=False) for t in thr]),
        "confidence": run_policy(model, ht, zt, yt, [masks_from_conf(conf_t, t) for t in torch.linspace(0, 1.0001, 41, device=DEV)]),
    }
    if is_mean:
        _, kl = masks_from_disagreement(zt, 0.0)
        kl_thr = torch.cat([torch.tensor([float("inf")], device=DEV),
                            torch.quantile(kl.reshape(-1), torch.linspace(1, 0, 30, device=DEV)),
                            torch.tensor([-float("inf")], device=DEV)])
        policies["disagreement"] = run_policy(model, ht, zt, yt, [masks_from_disagreement(zt, t)[0] for t in kl_thr])
    rc, ro = [], []
    for p in torch.linspace(0, 1, 21).tolist():
        c5, o5 = run_policy(model, ht, zt, yt, [random_mask(n, p, gen) for _ in range(5)])
        rc.append(c5.mean(1))
        ro.append(o5.mean(1))
    policies["random"] = (torch.stack(rc, 1), torch.stack(ro, 1))

    out = {"variant": variant, "node_macs": NODE_MACS, "budgets": list(BUDGETS), "score_gain_correlation": round(corr, 3),
           "curves": {}, "gaps": {}}
    for name, (cost_i, ok_i) in policies.items():
        cost, acc = cost_i.mean(0), ok_i.mean(0)
        out["curves"][name] = {"cost": [round(v, 3) for v in cost.tolist()], "acc": [round(v, 4) for v in acc.tolist()],
                               "acc_at_budgets": [round(v, 4) for v in S.acc_at(cost, acc, xs=BUDGETS).tolist()]}
    fixed = {}
    for d, nodes in ((0, 1), (1, 5), (2, 21)):
        m = torch.tensor([lv <= d for lv in LEVEL], device=DEV).expand(n, N_NODES)
        fixed[str(nodes)] = round((agg(model, ht, zt, m).argmax(-1) == yt).float().mean().item(), 4)
    out["fixed"] = fixed
    for a, b, xs in (("learned", "random", BUDGETS), ("learned", "confidence", BUDGETS), ("confidence", "random", BUDGETS),
                     ("learned", "learned_depth1", (2.0, 3.0, 4.0))):
        g = S.bootstrap_gap(policies[a], policies[b], xs=xs)
        out["gaps"][f"{a}-{b}"] = {k: round(v, 2) for k, v in g.items()}
        for x in xs:
            g1 = S.bootstrap_gap(policies[a], policies[b], xs=(x,))
            out["gaps"][f"{a}-{b}@{x:g}"] = {k: round(v, 2) for k, v in g1.items()}
    if is_mean:
        out["oracle"] = [round(v, 4) for v in oracle_curve(zt, yt)]
        for b_, xs in (("learned", (8.0, 11.0)), ("confidence", (8.0, 11.0)), ("random", (8.0, 11.0))):
            g = S.bootstrap_gap(policies["disagreement"], policies[b_], xs=xs)
            out["gaps"][f"disagreement-{b_}"] = {k: round(v, 2) for k, v in g.items()}

    # how the learned rule grows when it spends about 5 nodes per image on average
    cost_l = policies["learned"][0].mean(0)
    ti = int((cost_l - 5.0).abs().argmin())
    mask5 = masks_from_scores(score, thr[ti])
    counts = mask5.sum(1)
    pred5 = agg(model, ht, zt, mask5).argmax(-1)
    root_pred = zt[:, 0].argmax(-1)
    full_pred = agg(model, ht, zt, torch.ones(n, N_NODES, dtype=torch.bool, device=DEV)).argmax(-1)
    out["at5"] = {
        "avg_nodes": round(counts.float().mean().item(), 2), "acc": round((pred5 == yt).float().mean().item(), 4),
        "share_root_only": round((counts == 1).float().mean().item(), 4),
        "share_reaching_level2": round(mask5[:, 5:].any(1).float().mean().item(), 4),
        "node_count_hist": [round(v, 4) for v in (torch.bincount(counts, minlength=N_NODES + 1).float() / n).tolist()],
        "node_use": [round(v, 4) for v in mask5.float().mean(0).tolist()],
        "acc_root_only_images": round((pred5 == yt)[counts == 1].float().mean().item(), 4),
        "acc_expanded_images": round((pred5 == yt)[counts > 1].float().mean().item(), 4),
    }
    (run / "tree_eval.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    # the learned rule and its threshold, for the wall-clock test in tree_speed.py
    torch.save({"state": net.state_dict(), "n_feat": ft.shape[-1], "thr_at5": float(thr[ti])}, run / "gainnet.pt")

    # a few test images with the tree the learned rule grew for them
    from torchvision.datasets import CIFAR100
    names = CIFAR100(root="data", train=False, download=False).classes
    ok5, ok_root = pred5 == yt, root_pred == yt
    groups = {
        "根节点自己就答对，没有展开": (counts == 1) & ok5,
        "根节点答错，展开后答对": (~ok_root) & ok5 & (counts > 1),
        "展开了很多才答对": ok5 & (counts >= 11),
        "展开了仍然答错": (~ok5) & (counts > 1),
    }
    examples = []
    for title, sel in groups.items():
        for i in torch.nonzero(sel).flatten()[:3].tolist():
            examples.append({"group": title, "png": png_b64(xt[i]), "mask": mask5[i].int().tolist(),
                             "label": names[yt[i].item()], "pred": names[pred5[i].item()],
                             "root_pred": names[root_pred[i].item()], "full_pred": names[full_pred[i].item()],
                             "nodes": int(counts[i].item()), "correct": bool(ok5[i].item())})
    (run / "tree_examples.json").write_text(json.dumps(examples, ensure_ascii=False), encoding="utf-8")

    c = out["curves"]
    print(f"variant {variant}: fixed 1/5/21 nodes = {fixed}; score-gain correlation {corr:.3f}")
    print("budgets", BUDGETS)
    for name in ("learned", "confidence", "random", "learned_depth1", "disagreement"):
        if name in c:
            print(f"  {name:15s}", [round(100 * v, 1) for v in c[name]["acc_at_budgets"]])
    if is_mean:
        print("  oracle at 1,3,5,8,11,21 nodes:", [round(100 * out["oracle"][k - 1], 1) for k in (1, 3, 5, 8, 11, 21)])
    for k, g in out["gaps"].items():
        print(f"  gap {k:32s} {g['gap_pp']:+.2f} [{g['lo_pp']:+.2f}, {g['hi_pp']:+.2f}]")
    print("  at ~5 nodes:", out["at5"])


if __name__ == "__main__":
    main()
