"""Train a bank of 8 independent, full-image CIFAR ResNet-18s (report/tmlr_plan.md, E1a).

    python strong_train.py --seed 0
    python strong_train.py --seed 0 --epochs 2 --subset 4500 --tag smoke   # speed test

Differences from train.py (the 8 small direction modules):
  * every member sees the whole image; members differ in initialisation, batch order and augmentation
    (each member draws its own permutation of the training set and its own crops and flips);
  * the loss is the SUM over members of each member's mean cross-entropy, so every member is trained
    with the stated learning rate and weight decay (train.py averages over modules, which divides each
    module's effective learning rate by 8 and multiplies its effective weight decay by 8).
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
import torch.nn.functional as F

from data import NUM_CLASSES, NUM_DIR, augment, load_cifar100, normalize
from strong_models import ResNetBank, macs_per_member, params_per_member


def full_views(x: torch.Tensor) -> torch.Tensor:
    """(B, 3, 32, 32) -> (B, 8, 3, 32, 32): every member looks at the same whole image."""
    return x[:, None].expand(x.shape[0], NUM_DIR, *x.shape[1:])


@torch.no_grad()
def predict(model, x_uint8, batch=500):
    model.eval()
    out = []
    for i in range(0, len(x_uint8), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(full_views(normalize(x_uint8[i:i + batch]))).float())
    return torch.cat(out)


def summarize(logits, y):
    p = logits.softmax(-1)
    acc = (p.argmax(-1) == y[:, None]).float().mean(0)
    return {"acc_per_member": [round(a, 4) for a in acc.tolist()], "acc_single_mean": round(acc.mean().item(), 4),
            "acc_all8_mean_prob": round((p.mean(1).argmax(-1) == y).float().mean().item(), 4),
            "mean_max_prob": round(p.max(-1).values.mean().item(), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--tag", type=str, default="strong_r18")
    ap.add_argument("--save-every", type=int, default=10, help="write a resumable state every N epochs")
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    out = Path("results") / f"{args.tag}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    data = load_cifar100(device=dev)
    xtr, ytr = data["train"]
    if args.subset:
        xtr, ytr = xtr[:args.subset], ytr[:args.subset]
    xva, yva = data["val"]
    n = len(xtr)

    model = ResNetBank(NUM_DIR, NUM_CLASSES, args.width).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=args.wd)
    steps_per_epoch = math.ceil(n / args.batch)
    total_steps = args.epochs * steps_per_epoch
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    config = dict(vars(args))
    config.update(arch="resnet18-cifar", members=NUM_DIR, train_size=n, val_size=len(xva),
                  params_per_member=params_per_member(model), macs_per_member=macs_per_member(32, args.width),
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0), python=sys.version.split()[0])
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config), flush=True)

    # resume from <out>/state.pt if a previous run was interrupted (written every --save-every epochs)
    state_path, start_epoch, step = out / "state.pt", 1, 0
    if state_path.exists():
        state = torch.load(state_path, map_location=dev, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        gen.set_state(state["gen"].cpu())
        start_epoch, step = state["epoch"] + 1, state["step"]
        print(f"resuming after epoch {state['epoch']}", flush=True)
    log_f = open(out / "log.csv", "a" if start_epoch > 1 else "w", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    if start_epoch == 1:
        log.writerow(["epoch", "lr", "train_loss", "epoch_seconds", "val_acc_single_mean", "val_acc_all8"])
    t_start, epoch_times = time.time(), []
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        perms = torch.stack([torch.randperm(n, device=dev, generator=gen) for _ in range(NUM_DIR)])   # (8, n)
        loss_sum = torch.zeros((), device=dev)
        for i in range(steps_per_epoch):
            idx = perms[:, i * args.batch:(i + 1) * args.batch]                                   # (8, b)
            b = idx.shape[1]
            lr = 0.5 * args.lr * (1 + math.cos(math.pi * step / total_steps))
            for group in opt.param_groups:
                group["lr"] = lr
            xb = normalize(augment(xtr[idx.reshape(-1)], gen))                                    # (8b, 3, 32, 32)
            v = xb.view(NUM_DIR, b, 3, 32, 32).transpose(0, 1)                                    # (b, 8, 3, 32, 32)
            yb = ytr[idx].t().reshape(-1)                                                         # (b * 8,)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(v)
            mean_ce = F.cross_entropy(logits.float().reshape(-1, NUM_CLASSES), yb)
            loss = NUM_DIR * mean_ce                    # sum over members of each member's mean cross-entropy
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += mean_ce.detach()
            step += 1
        torch.cuda.synchronize()
        dt = time.time() - t0
        epoch_times.append(dt)
        train_loss = (loss_sum / steps_per_epoch).item()
        row = [epoch, f"{lr:.5f}", f"{train_loss:.4f}", f"{dt:.2f}", "", ""]
        msg = f"epoch {epoch:3d}/{args.epochs}  lr {lr:.4f}  loss {train_loss:.4f}  {dt:.1f}s"
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            s = summarize(predict(model, xva), yva)
            row[4], row[5] = s["acc_single_mean"], s["acc_all8_mean_prob"]
            msg += f"  val single {s['acc_single_mean']:.4f}  all-8 {s['acc_all8_mean_prob']:.4f}"
        log.writerow(row)
        log_f.flush()
        print(msg, flush=True)
        if epoch % args.save_every == 0 and epoch < args.epochs:
            tmp = out / "state.tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "epoch": epoch, "step": step}, tmp)
            tmp.replace(state_path)
    log_f.close()
    torch.save({"model": model.state_dict(), "config": config}, out / "ckpt.pt")
    state_path.unlink(missing_ok=True)
    steady = epoch_times[1:] or epoch_times
    metrics = {"val": summarize(predict(model, xva), yva), "seconds_total": round(time.time() - t_start, 1),
               "seconds_per_epoch": round(sum(steady) / len(steady), 2),
               "peak_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics), flush=True)
    if args.subset:
        per_epoch_full = metrics["seconds_per_epoch"] * 45000 / n
        print(f"estimate for a full run: {per_epoch_full:.1f} s/epoch, {per_epoch_full * args.epochs / 60:.0f} min for {args.epochs} epochs")


if __name__ == "__main__":
    main()
