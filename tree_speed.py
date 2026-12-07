"""Wall-clock test: does growing fewer nodes actually run faster on the GPU?

    python tree_speed.py

The growth-rule comparison in tree_eval.py computes all 21 nodes and masks them afterwards.
Here the adaptive tree is executed for real: level by level, only the nodes that were chosen are
computed, batched across images. Reports images per second and accuracy on the test set, for
batch size 256 and for single images. Writes results/tree_speed.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data import NUM_CLASSES, load_cifar100, normalize
from models import DirectionBank
from tree import build, tree_views
from tree_eval import GainNet, stats

DEV = "cuda"


def child_scores(gain, h_parent, chain_logits, level: int):
    """Scores of the four children of each parent, from the parent's own state: (P, 4)."""
    p = len(h_parent)
    st = stats(chain_logits.float())
    feats = []
    for s in range(4):
        slot = F.one_hot(torch.full((p,), s, device=DEV), 4).float()
        feats.append(torch.cat([h_parent.float(), slot, torch.full((p, 1), float(level), device=DEV), st], 1))
    return gain(torch.stack(feats, 1).reshape(p * 4, -1)).view(p, 4)


@torch.no_grad()
def adaptive_forward(model, gain, x, thr):
    """Grow each image's tree level by level and compute only the chosen nodes."""
    node, b = model.node, len(x)
    v0, v1, v2 = tree_views(x)
    h0, z0 = node(v0, x.new_zeros(b, node.state_dim), 0, torch.full((b,), 4, device=DEV))
    total, count = z0.float().clone(), torch.ones(b, device=DEV)
    bi, qi = (child_scores(gain, h0, z0, 0) > thr).nonzero(as_tuple=True)
    if len(bi):
        h1, z1 = node(v1[bi, qi], h0[bi], 1, qi)
        total.index_add_(0, bi, z1.float())
        count.index_add_(0, bi, torch.ones(len(bi), device=DEV))
        ni, si = (child_scores(gain, h1, (z0[bi].float() + z1.float()) / 2, 1) > thr).nonzero(as_tuple=True)
        if len(ni):
            _, z2 = node(v2[bi[ni], qi[ni], si], h1[ni], 2, si)
            total.index_add_(0, bi[ni], z2.float())
            count.index_add_(0, bi[ni], torch.ones(len(ni), device=DEV))
    return total / count[:, None], count


@torch.no_grad()
def full_forward(model, x):
    h, z = model.nodes(x)
    return z.float().mean(1)


@torch.no_grad()
def depth1_forward(model, x):
    """Root plus all four first-level children, nothing deeper (5 nodes, no decisions)."""
    node, b = model.node, len(x)
    v0, v1, _ = tree_views(x)
    h0, z0 = node(v0, x.new_zeros(b, node.state_dim), 0, torch.full((b,), 4, device=DEV))
    _, z1 = node(v1.reshape(b * 4, 3, 8, 8), h0.repeat_interleave(4, 0), 1, torch.arange(4, device=DEV).repeat(b))
    return (z0.float() + z1.float().view(b, 4, -1).sum(1)) / 5


@torch.no_grad()
def root_forward(model, x):
    v0 = F.avg_pool2d(x, 4)
    _, z0 = model.node(v0, x.new_zeros(len(x), model.node.state_dim), 0, torch.full((len(x),), 4, device=DEV))
    return z0.float()


def bench(fn, xs, repeats):
    """Images per second over the given list of input batches, after one warm-up pass."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for x in xs[:3]:
            fn(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            for x in xs:
                fn(x)
        torch.cuda.synchronize()
    return repeats * sum(len(x) for x in xs) / (time.perf_counter() - t0)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/grow_tree_noctx_s0")
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    run = Path(args.run)
    ckpt = torch.load(run / "ckpt.pt", map_location=DEV, weights_only=True)
    tree = build(ckpt["variant"]).to(DEV).to(memory_format=torch.channels_last)
    tree.load_state_dict(ckpt["model"])
    tree.eval()
    g = torch.load(run / "gainnet.pt", map_location=DEV, weights_only=True)
    gain = GainNet(g["n_feat"]).to(DEV)
    gain.load_state_dict(g["state"])
    gain.eval()
    thr = g["thr_at5"]
    mono = DirectionBank(1, NUM_CLASSES).to(DEV).to(memory_format=torch.channels_last)
    mono.load_state_dict(torch.load("results/grow_mono32_s0/ckpt.pt", map_location=DEV, weights_only=True)["model"])
    mono.eval()
    mono16 = DirectionBank(1, NUM_CLASSES).to(DEV).to(memory_format=torch.channels_last)
    mono16.load_state_dict(torch.load("results/grow_mono16_s0/ckpt.pt", map_location=DEV, weights_only=True)["model"])
    mono16.eval()

    xt_u8, yt = load_cifar100(device=DEV)["test"]
    xt = normalize(xt_u8)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        d1_hits = sum((depth1_forward(tree, xt[i:i + 1000]).argmax(-1) == yt[i:i + 1000]).sum().item() for i in range(0, len(xt), 1000))
    print(f"variant {ckpt['variant']}: fixed first level (5 nodes), executed for real: accuracy {100 * d1_hits / len(xt):.1f}%")

    # accuracy and average node count of the real adaptive execution on the whole test set
    hits, nodes = 0, 0.0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(xt), 1000):
            logits, count = adaptive_forward(tree, gain, xt[i:i + 1000], thr)
            hits += (logits.argmax(-1) == yt[i:i + 1000]).sum().item()
            nodes += count.sum().item()
    out = {"variant": ckpt["variant"], "adaptive_acc": hits / len(xt), "adaptive_avg_nodes": nodes / len(xt),
           "depth1_acc": d1_hits / len(xt), "throughput": {}}
    print(f"adaptive tree, executed for real: accuracy {100 * out['adaptive_acc']:.1f}%, {out['adaptive_avg_nodes']:.2f} nodes per image")

    fns = {
        "mono32": lambda x: mono(x[:, None]),
        "mono16": lambda x: mono16(F.avg_pool2d(x, 2)[:, None]),
        "tree_full_21": lambda x: full_forward(tree, x),
        "tree_depth1_5": lambda x: depth1_forward(tree, x),
        "tree_adaptive": lambda x: adaptive_forward(tree, gain, x, thr),
        "tree_root_only": lambda x: root_forward(tree, x),
    }
    for bs, repeats in ((256, 20), (1, 1)):
        n = 256 * 8 if bs == 256 else 300
        xs = [xt[i:i + bs] for i in range(0, n, bs)]
        out["throughput"][str(bs)] = {}
        for name, fn in fns.items():
            ips = max(bench(fn, xs, repeats) for _ in range(3))
            out["throughput"][str(bs)][name] = round(ips, 1)
            print(f"  batch {bs:3d}  {name:16s} {ips:10.0f} images/s")
    Path("results/tree_speed.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
