"""Small Vision Transformers for the fault-tolerance test (report/vit_plan.md).

    python vit.py --variant plain   # one ViT with ordinary feed-forward sublayers
    python vit.py --variant moe     # the same ViT, feed-forward sublayers are mixtures of 8 experts (top-2)
    python vit.py --variant bank    # 8 independent small ViTs, trained in one pass

The single models read the whole 32x32 image as 64 patches of 4x4; the 8 small models of the bank
use 16 patches of 8x8 so that their total compute matches the single plain ViT. Every layer carries
a leading "member" dimension M, so 8 independent models run as one batched forward pass (M = 1 for
the single models). Sizes were set after a speed test on the shared GPU (see report/vit_plan.md).
"""
from __future__ import annotations

import argparse
import copy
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

CONFIGS = {
    "plain": dict(m=1, d=192, depth=4, heads=3, hidden=384, moe=False, patch=4),
    "moe": dict(m=1, d=192, depth=4, heads=3, hidden=192, moe=True, patch=4),   # 2 experts of 192 per token = 384
    "bank": dict(m=8, d=112, depth=6, heads=2, hidden=224, moe=False, patch=8),
}
N_EXP, TOP_K = 8, 2


def patchify(x: torch.Tensor, patch: int) -> torch.Tensor:
    """(B,3,32,32) -> (B, tokens, 3 * patch * patch)."""
    b = x.shape[0]
    return x.unfold(2, patch, patch).unfold(3, patch, patch).permute(0, 2, 3, 1, 4, 5).reshape(b, (32 // patch) ** 2, 3 * patch * patch)


class BLinear(nn.Module):
    """M independent linear maps. x (M,B,T,din) or (1,B,T,din) -> (M,B,T,dout)."""

    def __init__(self, m: int, din: int, dout: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(m, din, dout))
        nn.init.trunc_normal_(self.weight, std=0.02)
        self.bias = nn.Parameter(torch.zeros(m, 1, 1, dout))

    def forward(self, x):
        # flatten (B,T) so the batched product runs over M only; broadcasting the weight over B is very slow
        m, (b, t) = self.weight.shape[0], x.shape[1:3]
        y = torch.matmul(x.reshape(x.shape[0], b * t, -1), self.weight)
        return y.reshape(m, b, t, -1) + self.bias


class BNorm(nn.Module):
    def __init__(self, m: int, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(m, 1, 1, d))
        self.bias = nn.Parameter(torch.zeros(m, 1, 1, d))

    def forward(self, x):
        return F.layer_norm(x, x.shape[-1:]) * self.weight + self.bias


class Attention(nn.Module):
    def __init__(self, m: int, d: int, heads: int):
        super().__init__()
        self.qkv, self.proj, self.heads = BLinear(m, d, 3 * d), BLinear(m, d, d), heads

    def forward(self, x):
        m, b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(m * b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(m, b, t, d))


class PlainFFN(nn.Module):
    def __init__(self, m: int, d: int, hidden: int):
        super().__init__()
        self.fc1, self.fc2 = BLinear(m, d, hidden), BLinear(m, hidden, d)

    def forward(self, x, **_):
        return self.fc2(F.gelu(self.fc1(x))), None


class MoEFFN(nn.Module):
    """Mixture of experts as the feed-forward sublayer (single model only).

    Every token is routed to its TOP_K best experts by a linear gate; the output is the gate-weighted
    sum of those experts' outputs. Training adds noise to the gate scores (noisy top-k gating).
    """

    def __init__(self, d: int, hidden: int, n_exp: int = N_EXP, k: int = TOP_K):
        super().__init__()
        self.k, self.n_exp = k, n_exp
        self.w1 = nn.Parameter(torch.empty(n_exp, d, hidden))
        self.w2 = nn.Parameter(torch.empty(n_exp, hidden, d))
        nn.init.trunc_normal_(self.w1, std=0.02)
        nn.init.trunc_normal_(self.w2, std=0.02)
        self.b1 = nn.Parameter(torch.zeros(n_exp, 1, 1, hidden))
        self.b2 = nn.Parameter(torch.zeros(n_exp, 1, 1, d))
        self.gate = nn.Linear(d, n_exp)

    def forward(self, x, noise_std: float = 0.0, gen=None, mask=None, collect: bool = False):
        u = x[0]
        b, t, d = u.shape
        n, e, hid = b * t, self.n_exp, self.w1.shape[-1]
        uf = u.reshape(n, d)
        r = self.gate(uf).float()
        if mask is not None:                       # distrusted experts cannot be chosen
            r = r.masked_fill(mask.view(1, -1), -1e9)
        if noise_std > 0:
            r = r + noise_std * torch.randn(r.shape, device=r.device, generator=gen)
        top = r.topk(self.k, dim=-1)
        g = torch.zeros_like(r).scatter(1, top.indices, top.values.softmax(-1))     # (n, E), zero for unused experts
        load = g.sum(0)
        aux = {"cv2": load.var() / load.mean().pow(2)}
        # All experts as one wide layer whose hidden units are grouped by expert; the gate zeroes the
        # groups of the experts a token does not use. Identical to sum_e g_e * expert_e(u), with two
        # large matrix products instead of many small ones (far faster on a shared GPU).
        h = F.gelu(uf @ self.w1.permute(1, 0, 2).reshape(d, e * hid) + self.b1.reshape(e * hid)).view(n, e, hid)
        y = (h * g[..., None].to(h.dtype)).reshape(n, e * hid) @ self.w2.reshape(e * hid, d) + g.to(h.dtype) @ self.b2.reshape(e, d)
        if collect:
            with torch.no_grad():
                o = torch.einsum("neh,ehd->ned", h.float(), self.w2.float()) + self.b2.reshape(1, e, d).float()
                sel = g > 0
                pick = lambda idx: o.gather(1, idx[:, None, None].expand(-1, 1, d)).squeeze(1)
                i0, i1 = top.indices[:, 0], top.indices[:, 1]
                cos = F.cosine_similarity(pick(i0), pick(i1), dim=-1)
                cos_sum = torch.zeros(e, device=o.device).index_add_(0, i0, cos).index_add_(0, i1, cos)
                aux.update(norm_sum=(o.norm(dim=-1) * sel).sum(0), count=sel.sum(0).float(), cos_sum=cos_sum, cos=cos, top=top.indices)
        return y.reshape(1, b, t, d), aux


class Block(nn.Module):
    def __init__(self, m, d, heads, hidden, moe):
        super().__init__()
        self.n1, self.attn, self.n2 = BNorm(m, d), Attention(m, d, heads), BNorm(m, d)
        self.ffn = MoEFFN(d, hidden) if moe else PlainFFN(m, d, hidden)

    def forward(self, x, **kw):
        x = x + self.attn(self.n1(x))
        y, aux = self.ffn(self.n2(x), **kw)
        return x + y, aux


class ViT(nn.Module):
    def __init__(self, m=1, d=192, depth=4, heads=3, hidden=384, moe=False, patch=4, num_classes=NUM_CLASSES):
        super().__init__()
        assert not (moe and m != 1)
        self.m, self.depth, self.moe, self.patch = m, depth, moe, patch
        self.embed = BLinear(m, 3 * patch * patch, d)
        self.pos = nn.Parameter(torch.zeros(m, 1, (32 // patch) ** 2, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(m, d, heads, hidden, moe) for _ in range(depth)])
        self.norm, self.head = BNorm(m, d), BLinear(m, d, num_classes)

    def forward(self, x, noise_std=0.0, gen=None, masks=None, collect=False):
        """x (B,3,32,32) normalised -> logits (B,M,C) and one aux dict per block (None for plain blocks).

        x may also be (M,B,3,32,32): a separate input for every member (input faults on single members).
        masks: optional list with one (E,) bool tensor per block; True = that expert is not to be used.
        """
        if x.dim() == 5:
            m, b = x.shape[:2]
            patches = patchify(x.reshape(m * b, *x.shape[2:]), self.patch).reshape(m, b, -1, 3 * self.patch ** 2)
        else:
            patches = patchify(x, self.patch)[None]
        t = self.embed(patches) + self.pos
        aux = []
        for i, blk in enumerate(self.blocks):
            kw = dict(noise_std=noise_std, gen=gen, mask=None if masks is None else masks[i], collect=collect) if self.moe else {}
            t, a = blk(t, **kw)
            aux.append(a)
        t = self.norm(t).mean(2, keepdim=True)
        return self.head(t)[:, :, 0].permute(1, 0, 2), aux


def build(variant: str) -> ViT:
    return ViT(**CONFIGS[variant])


def macs(variant: str) -> float:
    """Multiply-accumulates per image of ONE member, counting only the experts a token actually uses."""
    c = CONFIGS[variant]
    d, h, t = c["d"], c["hidden"], (32 // c["patch"]) ** 2
    attn = t * 4 * d * d + 2 * t * t * d
    ffn = t * (TOP_K * 2 * d * h + d * N_EXP) if c["moe"] else t * 2 * d * h
    return t * 3 * c["patch"] ** 2 * d + c["depth"] * (attn + ffn) + d * NUM_CLASSES


# ---------- fault helpers (used by vit_eval.py) ----------

def corrupt_expert(model: ViT, blocks, expert: int, seed: int, sigma: float = 1.0) -> ViT:
    """F4 on one expert: p <- p + sigma * |p| * N(0,1) for that expert's weights in the given blocks."""
    bad = copy.deepcopy(model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for b in blocks:
            f = bad.blocks[b].ffn
            for p in (f.w1, f.b1, f.w2, f.b2):
                noise = torch.randn(p[expert].shape, generator=gen).to(p.device, p.dtype)
                p[expert] += sigma * p[expert].abs() * noise
    return bad


def corrupt_hidden_units(model: ViT, blocks, share: float, seed: int, sigma: float = 1.0, zero: bool = False) -> ViT:
    """Plain ViT: F4 on a random share of the feed-forward hidden units in the given blocks
    (their incoming weights and bias, and their outgoing weights). zero=True removes those units instead."""
    bad = copy.deepcopy(model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for b in blocks:
            f = bad.blocks[b].ffn
            hid = f.fc1.weight.shape[-1]
            units = torch.randperm(hid, generator=gen)[:max(1, round(share * hid))].to(f.fc1.weight.device)
            parts = [(f.fc1.weight, (0, slice(None), units)), (f.fc1.bias, (0, 0, 0, units)), (f.fc2.weight, (0, units, slice(None)))]
            for p, idx in parts:
                if zero:
                    if p is not f.fc2.weight:
                        p[idx] = 0
                else:
                    noise = torch.randn(p[idx].shape, generator=gen).to(p.device, p.dtype)
                    p[idx] += sigma * p[idx].abs() * noise
    return bad


def corrupt_random_share(model: ViT, share: float, seed: int, sigma: float = 1.0) -> ViT:
    """F4 on a random share of ALL individual parameters."""
    bad = copy.deepcopy(model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for p in bad.parameters():
            noise = torch.randn(p.shape, generator=gen)
            pick = torch.rand(p.shape, generator=gen) < share
            p.add_((sigma * p.abs().cpu() * noise * pick).to(p.device, p.dtype))
    return bad


# ---------- training ----------

@torch.no_grad()
def evaluate(model: ViT, x_u8, y, batch=1000) -> dict:
    model.eval()
    hit_single, hit_all = 0.0, 0
    for i in range(0, len(x_u8), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(normalize(x_u8[i:i + batch]))
        p = logits.float().softmax(-1)
        yb = y[i:i + batch]
        hit_single += (p.argmax(-1) == yb[:, None]).float().mean(1).sum().item()
        hit_all += (p.mean(1).argmax(-1) == yb).sum().item()
    return {"acc_single": round(hit_single / len(x_u8), 4), "acc_all_members": round(hit_all / len(x_u8), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(CONFIGS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--smooth", type=float, default=0.1)
    ap.add_argument("--balance", type=float, default=0.1)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--tag", type=str, default="vit")
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    out = Path("results") / f"{args.tag}_{args.variant}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    data = load_cifar100(device=dev)
    xtr, ytr = data["train"]
    if args.subset:
        xtr, ytr = xtr[:args.subset], ytr[:args.subset]
    xva, yva = data["val"]
    n = len(xtr)

    model = build(args.variant).to(dev)
    decay = [p for name, p in model.named_parameters() if name.endswith(("weight", "w1", "w2")) and "n1" not in name and "n2" not in name and "norm" not in name]
    ids = {id(p) for p in decay}
    rest = [p for p in model.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": rest, "weight_decay": 0.0}], lr=args.lr)
    steps_per_epoch = math.ceil(n / args.batch)
    total_steps, warm_steps = args.epochs * steps_per_epoch, args.warmup * steps_per_epoch
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    cfg = CONFIGS[args.variant]

    config = dict(vars(args))
    config.update(model=cfg, train_size=n, params=sum(p.numel() for p in model.parameters()),
                  macs_per_member=macs(args.variant), macs_total=macs(args.variant) * cfg["m"],
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0), python=sys.version.split()[0])
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(config, ensure_ascii=False), flush=True)

    log_f = open(out / "log.csv", "w", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    log.writerow(["epoch", "lr", "train_loss", "balance_cv2", "epoch_seconds", "val"])
    step, t_start, epoch_times = 0, time.time(), []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(n, device=dev, generator=gen)
        loss_sum, cv_sum = torch.zeros((), device=dev), torch.zeros((), device=dev)
        for i in range(steps_per_epoch):
            idx = perm[i * args.batch:(i + 1) * args.batch]
            if step < warm_steps:
                lr = args.lr * (step + 1) / warm_steps
            else:
                lr = 0.5 * args.lr * (1 + math.cos(math.pi * (step - warm_steps) / max(1, total_steps - warm_steps)))
            for group in opt.param_groups:
                group["lr"] = lr
            frac = step / total_steps
            noise_std = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac))
            x, yb = normalize(augment(xtr[idx], gen)), ytr[idx]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, aux = model(x, noise_std=noise_std if cfg["moe"] else 0.0, gen=gen)
            m = logits.shape[1]
            loss = F.cross_entropy(logits.float().reshape(-1, NUM_CLASSES), yb.repeat_interleave(m), label_smoothing=args.smooth)
            cv2 = torch.zeros((), device=dev)
            if cfg["moe"]:
                cv2 = torch.stack([a["cv2"] for a in aux]).sum()      # one balance term per block, weight 0.1 each
                loss = loss + args.balance * cv2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach()
            cv_sum += cv2.detach()
            step += 1
        torch.cuda.synchronize()
        dt = time.time() - t0
        epoch_times.append(dt)
        train_loss, cv = (loss_sum / steps_per_epoch).item(), (cv_sum / steps_per_epoch).item()
        msg, val = f"epoch {epoch:3d}/{args.epochs}  lr {lr:.5f}  loss {train_loss:.4f}  cv2 {cv:.3f}  {dt:.1f}s", ""
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val = evaluate(model, xva, yva)
            msg += f"  val {val}"
        log.writerow([epoch, f"{lr:.6f}", f"{train_loss:.4f}", f"{cv:.4f}", f"{dt:.2f}", json.dumps(val) if val else ""])
        log_f.flush()
        print(msg, flush=True)
    log_f.close()

    torch.save({"model": model.state_dict(), "variant": args.variant}, out / "ckpt.pt")
    steady = epoch_times[1:] or epoch_times
    metrics = {"val": evaluate(model, xva, yva), "test": evaluate(model, *data["test"]),
               "seconds_total": round(time.time() - t_start, 1), "seconds_per_epoch": round(sum(steady) / len(steady), 2),
               "peak_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20)}
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    if args.subset:
        full = metrics["seconds_per_epoch"] * 45000 / n
        print(f"estimate for a full run: {full:.1f} s/epoch, {full * 100 / 60:.0f} min for 100 epochs")


if __name__ == "__main__":
    main()
