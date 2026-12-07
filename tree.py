"""Growing-tree experiment (report/tree_plan.md).

A quadtree of nodes over the image. Every node is the same small network (shared convolution
weights, level-specific BatchNorm) and always sees an 8x8 input. The root sees the whole image
at 8x8. When a node expands, each child sees one quadrant of the parent's region at twice the
resolution and receives the parent's state. Three levels: 1 + 4 + 16 = 21 nodes.

    python tree.py --variant tree          # children receive the parent's state, outputs are summed
    python tree.py --variant tree_noctx    # children do not receive the parent's state
    python tree.py --variant tree_attn     # outputs are combined by attention over existing nodes
    python tree.py --variant mono32        # the same layers on the whole 32x32 image
    python tree.py --variant mono16        # the same layers on the image downsampled to 16x16
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import NUM_CLASSES, augment, load_cifar100, normalize
from models import DirectionBank, macs_per_direction

N_NODES = 21
PARENT = [-1] + [0] * 4 + [1 + q for q in range(4) for _ in range(4)]
LEVEL = [0] + [1] * 4 + [2] * 16
NODE_MACS = macs_per_direction(8)  # one node's forward pass on an 8x8 input


def tree_views(x: torch.Tensor):
    """x (B,3,32,32) -> root view (B,3,8,8), level-1 views (B,4,3,8,8), level-2 views (B,4,4,3,8,8).

    Level-1 index q = 2*row + col of the quadrant. Level-2 index [q, s]: s = 2*row + col inside q.
    """
    b = x.shape[0]
    v0 = F.avg_pool2d(x, 4)
    v1 = F.avg_pool2d(x, 2).unfold(2, 8, 8).unfold(3, 8, 8)            # B,3,2,2,8,8
    v1 = v1.permute(0, 2, 3, 1, 4, 5).reshape(b, 4, 3, 8, 8)
    v2 = x.unfold(2, 8, 8).unfold(3, 8, 8).permute(0, 2, 3, 1, 4, 5)    # B,r,c,3,8,8 with r,c in 0..3
    v2 = v2.reshape(b, 2, 2, 2, 2, 3, 8, 8).permute(0, 1, 3, 2, 4, 5, 6, 7).reshape(b, 4, 4, 3, 8, 8)
    return v0, v1, v2


class NodeNet(nn.Module):
    """The one node type. Same layers as a direction module, plus conditioning on the parent's state."""

    def __init__(self, num_classes: int = 100, width: int = 64, levels: int = 3, use_ctx: bool = True):
        super().__init__()
        w, w2 = width, 2 * width
        self.w, self.w2, self.state_dim, self.use_ctx = w, w2, w2, use_ctx

        def conv(cin, cout, stride=1):
            return nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)

        def bns(c):
            return nn.ModuleList([nn.BatchNorm2d(c) for _ in range(levels)])

        self.stem, self.r1a, self.r1b = conv(3, w), conv(w, w), conv(w, w)
        self.down, self.r2a, self.r2b = conv(w, w2, 2), conv(w2, w2), conv(w2, w2)
        self.bn_stem, self.bn_r1a, self.bn_r1b = bns(w), bns(w), bns(w)
        self.bn_down, self.bn_r2a, self.bn_r2b = bns(w2), bns(w2), bns(w2)
        self.level_emb = nn.Embedding(levels, 32)
        self.child_emb = nn.Embedding(5, 32)  # 0..3 = which quadrant of the parent, 4 = root
        self.film = nn.Sequential(nn.Linear(w2 + 64, 256), nn.ReLU(), nn.Linear(256, 2 * w + 2 * w2))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.fc = nn.Linear(w2, num_classes)

    def forward(self, view, parent_state, level: int, child_idx):
        if not self.use_ctx:
            parent_state = torch.zeros_like(parent_state)
        lev = self.level_emb.weight[level].expand(view.shape[0], -1)
        ctx = self.film(torch.cat([parent_state, lev, self.child_emb(child_idx)], 1))
        g1, b1, g2, b2 = ctx.split([self.w, self.w, self.w2, self.w2], 1)
        x = view.contiguous(memory_format=torch.channels_last)
        x = F.relu(self.bn_stem[level](self.stem(x)))
        x = x * (1 + g1[:, :, None, None]) + b1[:, :, None, None]
        y = F.relu(self.bn_r1a[level](self.r1a(x)))
        x = F.relu(x + self.bn_r1b[level](self.r1b(y)))
        x = F.relu(self.bn_down[level](self.down(x)))
        x = x * (1 + g2[:, :, None, None]) + b2[:, :, None, None]
        y = F.relu(self.bn_r2a[level](self.r2a(x)))
        x = F.relu(x + self.bn_r2b[level](self.r2b(y)))
        h = x.mean(dim=(2, 3))
        return h, self.fc(h)


class TreeNet(nn.Module):
    def __init__(self, num_classes: int = 100, use_ctx: bool = True, agg: str = "sum"):
        super().__init__()
        self.node = NodeNet(num_classes, use_ctx=use_ctx)
        self.agg = agg
        if agg == "attn":
            d = self.node.state_dim
            self.node_emb = nn.Parameter(torch.randn(N_NODES, d) * 0.02)
            self.attn = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=0.0,
                                                   batch_first=True, norm_first=True)
            self.head = nn.Linear(d, num_classes)

    def nodes(self, x: torch.Tensor):
        """Run all 21 nodes. Returns states H (B,21,D) and per-node logits Z (B,21,C).

        A node's output depends only on its own view and its ancestors, never on its siblings,
        so the same H and Z serve every possible tree.
        """
        b, dev = x.shape[0], x.device
        v0, v1, v2 = tree_views(x)
        h0, z0 = self.node(v0, x.new_zeros(b, self.node.state_dim), 0, torch.full((b,), 4, device=dev))
        c1 = torch.arange(4, device=dev).repeat(b)
        h1, z1 = self.node(v1.reshape(b * 4, 3, 8, 8), h0.repeat_interleave(4, 0), 1, c1)
        c2 = torch.arange(4, device=dev).repeat(b * 4)
        h2, z2 = self.node(v2.reshape(b * 16, 3, 8, 8), h1.repeat_interleave(4, 0), 2, c2)
        h = torch.cat([h0[:, None], h1.view(b, 4, -1), h2.view(b, 16, -1)], 1)
        z = torch.cat([z0[:, None], z1.view(b, 4, -1), z2.view(b, 16, -1)], 1)
        return h, z

    def aggregate(self, h: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """mask (B,K,21) bool, True = node exists. Returns logits (B,K,C)."""
        if self.agg == "sum":
            # mean over existing nodes: a plain sum multiplies the shared node weights' gradient by
            # the number of nodes and diverged in the smoke test
            m = mask.to(z.dtype)
            return torch.einsum("bkn,bnc->bkc", m, z) / m.sum(-1, keepdim=True)
        b, k, n = mask.shape
        tok = (h + self.node_emb.to(h.dtype))[:, None].expand(b, k, n, -1).reshape(b * k, n, -1)
        out = self.attn(tok, src_key_padding_mask=~mask.reshape(b * k, n))
        return self.head(out[:, 0]).view(b, k, -1)


def random_masks(b: int, k: int, device, gen: torch.Generator) -> torch.Tensor:
    """(B,K,21) random trees: every child of an existing node exists with the same probability p ~ U(0,1)."""
    p = torch.rand(b, k, 1, device=device, generator=gen)
    m1 = torch.rand(b, k, 4, device=device, generator=gen) < p
    m2 = (torch.rand(b, k, 16, device=device, generator=gen) < p) & m1.repeat_interleave(4, dim=2)
    return torch.cat([torch.ones(b, k, 1, dtype=torch.bool, device=device), m1, m2], 2)


def depth_mask(b: int, depth: int, device) -> torch.Tensor:
    """(B,1,21) full tree down to the given depth (0 = root only, 1 = 5 nodes, 2 = all 21)."""
    m = torch.tensor([lv <= depth for lv in LEVEL], dtype=torch.bool, device=device)
    return m.expand(b, 1, N_NODES)


MONO_SIZE = {"mono32": 32, "mono24": 24, "mono16": 16}


def build(variant: str):
    if variant == "tree":
        return TreeNet(NUM_CLASSES, use_ctx=True, agg="sum")
    if variant == "tree_noctx":
        return TreeNet(NUM_CLASSES, use_ctx=False, agg="sum")
    if variant == "tree_attn":
        return TreeNet(NUM_CLASSES, use_ctx=True, agg="attn")
    if variant in MONO_SIZE:
        return DirectionBank(1, NUM_CLASSES)
    raise ValueError(variant)


def mono_input(x: torch.Tensor, variant: str) -> torch.Tensor:
    """The whole image at the variant's resolution, as a single view."""
    size = MONO_SIZE[variant]
    return (x if size == 32 else F.interpolate(x, size=size, mode="area"))[:, None]


@torch.no_grad()
def evaluate(model, variant: str, x_u8, y, batch: int = 1000) -> dict:
    model.eval()
    hits = {}
    for i in range(0, len(x_u8), batch):
        x, yb = normalize(x_u8[i:i + batch]), y[i:i + batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if variant.startswith("mono"):
                preds = {"acc": model(mono_input(x, variant))[:, 0].argmax(-1)}
            else:
                h, z = model.nodes(x)
                preds = {f"acc_depth{d}": model.aggregate(h, z, depth_mask(len(x), d, x.device))[:, 0].argmax(-1)
                         for d in (0, 1, 2)}
        for k, p in preds.items():
            hits[k] = hits.get(k, 0) + (p == yb).sum().item()
    return {k: round(v / len(x_u8), 4) for k, v in hits.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["tree", "tree_noctx", "tree_attn", "mono32", "mono24", "mono16"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--trees-per-image", type=int, default=4)
    ap.add_argument("--tag", type=str, default="grow")
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    out = Path("results") / f"{args.tag}_{args.variant}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    data = load_cifar100(device=dev)
    xtr, ytr = data["train"]
    if args.subset:
        xtr, ytr = xtr[:args.subset], ytr[:args.subset]
    xva, yva = data["val"]
    n = len(xtr)

    model = build(args.variant).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=args.wd)
    steps_per_epoch = math.ceil(n / args.batch)
    total_steps = args.epochs * steps_per_epoch
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    is_mono = args.variant.startswith("mono")

    config = dict(vars(args))
    config.update(
        train_size=n, params=sum(p.numel() for p in model.parameters()),
        macs_full=(macs_per_direction(MONO_SIZE[args.variant]) if is_mono else N_NODES * NODE_MACS),
        node_macs=NODE_MACS, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0),
        python=sys.version.split()[0],
    )
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(config, ensure_ascii=False), flush=True)

    log_f = open(out / "log.csv", "w", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    log.writerow(["epoch", "lr", "train_loss", "epoch_seconds", "val"])
    step, t_start, epoch_times = 0, time.time(), []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(n, device=dev, generator=gen)
        loss_sum = torch.zeros((), device=dev)
        for i in range(steps_per_epoch):
            idx = perm[i * args.batch:(i + 1) * args.batch]
            lr = 0.5 * args.lr * (1 + math.cos(math.pi * step / total_steps))
            for group in opt.param_groups:
                group["lr"] = lr
            x, yb = normalize(augment(xtr[idx], gen)), ytr[idx]
            b = len(idx)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if is_mono:
                    logits = model(mono_input(x, args.variant))            # (B,1,C)
                else:
                    h, z = model.nodes(x)
                    # root only, full tree, and K random trees: every one of them must predict well
                    masks = torch.cat([depth_mask(b, 0, dev), depth_mask(b, 2, dev),
                                       random_masks(b, args.trees_per_image, dev, gen)], 1)
                    logits = model.aggregate(h, z, masks)                   # (B,K+2,C)
            k = logits.shape[1]
            loss = F.cross_entropy(logits.float().reshape(-1, NUM_CLASSES), yb.repeat_interleave(k))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach()
            step += 1
        torch.cuda.synchronize()
        dt = time.time() - t0
        epoch_times.append(dt)
        train_loss = (loss_sum / steps_per_epoch).item()
        msg, val = f"epoch {epoch:3d}/{args.epochs}  lr {lr:.4f}  loss {train_loss:.4f}  {dt:.1f}s", ""
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val = evaluate(model, args.variant, xva, yva)
            msg += f"  val {val}"
        log.writerow([epoch, f"{lr:.5f}", f"{train_loss:.4f}", f"{dt:.2f}", json.dumps(val) if val else ""])
        log_f.flush()
        print(msg, flush=True)
    log_f.close()

    torch.save({"model": model.state_dict(), "variant": args.variant}, out / "ckpt.pt")
    steady = epoch_times[1:] or epoch_times
    metrics = {
        "val": evaluate(model, args.variant, xva, yva),
        "test": evaluate(model, args.variant, *data["test"]),
        "seconds_total": round(time.time() - t_start, 1),
        "seconds_per_epoch": round(sum(steady) / len(steady), 2),
        "peak_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    if args.subset:
        full = metrics["seconds_per_epoch"] * 45000 / n
        print(f"estimate for a full run: {full:.1f} s/epoch, {full * 200 / 60:.0f} min for 200 epochs")


if __name__ == "__main__":
    main()
