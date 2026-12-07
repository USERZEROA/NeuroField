"""Specialisation versus redundancy (report/moe_plan.md).

Eight nodes of the usual architecture, each looking at the whole image downsampled to 16x16.

    python moe.py --variant gen     # generalists: 8 independent classifiers, no centre
    python moe.py --variant moe2    # specialists: centre + nodes trained jointly, 2 nodes per image
    python moe.py --variant moe3    # specialists: 3 nodes per image
    python moe.py --variant moe2s   # specialists with a shared base: as moe2, and every node is also
                                    # trained as a generalist on every image (weight 0.5)

In the moe variants the centre is the same architecture on an 8x8 thumbnail and outputs one
score per node. Training uses noisy top-k gating and the mixture negative log-likelihood, so a
node is only credited for the images it was assigned, which is what drives specialisation.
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

N_EXP = 8
EXPERT_MACS = macs_per_direction(16)
CENTRE_MACS = macs_per_direction(8, num_classes=N_EXP)


class Team(nn.Module):
    def __init__(self, with_centre: bool):
        super().__init__()
        self.experts = DirectionBank(N_EXP, NUM_CLASSES)
        self.centre = DirectionBank(1, N_EXP) if with_centre else None

    def expert_logits(self, x: torch.Tensor) -> torch.Tensor:
        """x (B,3,32,32) normalised -> (B, 8, C). Every node sees the same 16x16 image."""
        x16 = F.avg_pool2d(x, 2)
        return self.experts(x16[:, None].expand(-1, N_EXP, -1, -1, -1))

    def centre_scores(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 8) score of each node for this image, from the 8x8 thumbnail."""
        return self.centre(F.avg_pool2d(x, 4)[:, None])[:, 0]


def gate(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Softmax over the k best-scored nodes, zero elsewhere: (B, 8)."""
    top = scores.topk(k, dim=1).indices
    masked = torch.full_like(scores, -float("inf")).scatter(1, top, scores.gather(1, top))
    return masked.softmax(1)


def mixture_logprob(logits: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """log of the gate-weighted mixture of the nodes' probabilities: (B, C)."""
    return (g[..., None] * logits.float().softmax(-1)).sum(1).clamp_min(1e-8).log()


@torch.no_grad()
def evaluate(model: Team, variant: str, k: int, x_u8, y, batch=1000) -> dict:
    model.eval()
    hit = {"all8_mean": 0, "single_mean": 0.0, "top1": 0, "topk": 0}
    for i in range(0, len(x_u8), batch):
        x, yb = normalize(x_u8[i:i + batch]), y[i:i + batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.expert_logits(x).float()
            s = model.centre_scores(x).float() if model.centre is not None else None
        p = z.softmax(-1)
        hit["all8_mean"] += (p.mean(1).argmax(-1) == yb).sum().item()
        hit["single_mean"] += (p.argmax(-1) == yb[:, None]).float().mean(1).sum().item()
        if s is not None:
            hit["top1"] += (mixture_logprob(z, gate(s, 1)).argmax(-1) == yb).sum().item()
            hit["topk"] += (mixture_logprob(z, gate(s, k)).argmax(-1) == yb).sum().item()
    out = {k_: round(v / len(x_u8), 4) for k_, v in hit.items()}
    if model.centre is None:
        out.pop("top1"), out.pop("topk")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["gen", "moe2", "moe3", "moe2s"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--balance", type=float, default=0.1)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--tag", type=str, default="team")
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    out = Path("results") / f"{args.tag}_{args.variant}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    k = {"gen": 0, "moe2": 2, "moe3": 3, "moe2s": 2}[args.variant]
    shared = 0.5 if args.variant == "moe2s" else 0.0
    data = load_cifar100(device=dev)
    xtr, ytr = data["train"]
    if args.subset:
        xtr, ytr = xtr[:args.subset], ytr[:args.subset]
    xva, yva = data["val"]
    n = len(xtr)

    model = Team(with_centre=k > 0).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=args.wd)
    steps_per_epoch = math.ceil(n / args.batch)
    total_steps = args.epochs * steps_per_epoch
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    config = dict(vars(args))
    config.update(k=k, train_size=n, params=sum(p.numel() for p in model.parameters()), expert_macs=EXPERT_MACS,
                  centre_macs=CENTRE_MACS if k else 0, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0),
                  python=sys.version.split()[0])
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
            frac = step / total_steps
            lr = 0.5 * args.lr * (1 + math.cos(math.pi * frac))
            for group in opt.param_groups:
                group["lr"] = lr
            x, yb = normalize(augment(xtr[idx], gen)), ytr[idx]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model.expert_logits(x)
                s = model.centre_scores(x) if k else None
            if k == 0:
                loss = F.cross_entropy(z.float().reshape(-1, NUM_CLASSES), yb.repeat_interleave(N_EXP))
                cv2 = torch.zeros((), device=dev)
            else:
                noise_std = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac))
                noisy = s.float() + noise_std * torch.randn(s.shape, device=dev, generator=gen)
                g = gate(noisy, k)
                nll = F.nll_loss(mixture_logprob(z, g), yb)
                load = g.sum(0)
                cv2 = load.var() / load.mean().pow(2)
                loss = nll + args.balance * cv2
                if shared:
                    # shared base: every node also learns every image, so any node can stand in for another
                    loss = loss + shared * F.cross_entropy(z.float().reshape(-1, NUM_CLASSES), yb.repeat_interleave(N_EXP))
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
        msg, val = f"epoch {epoch:3d}/{args.epochs}  lr {lr:.4f}  loss {train_loss:.4f}  cv2 {cv:.3f}  {dt:.1f}s", ""
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val = evaluate(model, args.variant, max(k, 1), xva, yva)
            msg += f"  val {val}"
        log.writerow([epoch, f"{lr:.5f}", f"{train_loss:.4f}", f"{cv:.4f}", f"{dt:.2f}", json.dumps(val) if val else ""])
        log_f.flush()
        print(msg, flush=True)
    log_f.close()

    torch.save({"model": model.state_dict(), "variant": args.variant, "k": k}, out / "ckpt.pt")
    steady = epoch_times[1:] or epoch_times
    metrics = {
        "val": evaluate(model, args.variant, max(k, 1), xva, yva),
        "test": evaluate(model, args.variant, max(k, 1), *data["test"]),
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
