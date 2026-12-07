"""Train the 8 direction modules once, as independent classifiers (PROPOSAL.md step 3).

    python train.py --layout 20 --seed 0
    python train.py --layout 20 --seed 0 --epochs 2 --subset 2000 --tag smoke   # smoke test
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data import DIRECTIONS, NUM_CLASSES, NUM_DIR, augment, load_cifar100, normalize, views
from models import DirectionBank, macs_per_direction, params_per_direction


@torch.no_grad()
def predict(model, x_uint8, layout, batch=1000):
    """Clean logits for every direction: (N, 8, C) float32."""
    model.eval()
    out = []
    for i in range(0, len(x_uint8), batch):
        v = views(normalize(x_uint8[i:i + batch]), layout)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(v).float())
    return torch.cat(out)


def summarize(logits, y):
    """Per-direction accuracy, accuracy of the equal-weight mean, and mean max-probability."""
    p = logits.softmax(-1)
    acc_dir = (p.argmax(-1) == y[:, None]).float().mean(0)
    return {
        "acc_per_direction": [round(a, 4) for a in acc_dir.tolist()],
        "acc_single_mean": round(acc_dir.mean().item(), 4),
        "acc_all8_mean_prob": round((p.mean(1).argmax(-1) == y).float().mean().item(), 4),
        "mean_max_prob": round(p.max(-1).values.mean().item(), 4),
    }


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", type=int, default=20, help="side length of each view (20 = v1 layout)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--subset", type=int, default=0, help="use only the first N training images (smoke test)")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--tag", type=str, default="pilot")
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    out = Path("results") / f"{args.tag}_L{args.layout}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    data = load_cifar100(device=dev)
    xtr, ytr = data["train"]
    if args.subset:
        xtr, ytr = xtr[:args.subset], ytr[:args.subset]
    xva, yva = data["val"]
    n = len(xtr)

    model = DirectionBank(NUM_DIR, NUM_CLASSES).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=args.wd)
    steps_per_epoch = math.ceil(n / args.batch)
    total_steps = args.epochs * steps_per_epoch
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    config = dict(vars(args))
    config.update(
        train_size=n, val_size=len(xva), params_per_direction=params_per_direction(model),
        macs_per_direction=macs_per_direction(args.layout), git_commit=git_commit(),
        torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
        python=sys.version.split()[0], directions=DIRECTIONS,
    )
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(config, ensure_ascii=False))

    log_f = open(out / "log.csv", "w", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    log.writerow(["epoch", "lr", "train_loss", "epoch_seconds", "val_acc_single_mean", "val_acc_all8"])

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
            v = views(normalize(augment(xtr[idx], gen)), args.layout)
            yb = ytr[idx]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(v)
            # mean over directions of each direction's cross-entropy
            loss = F.cross_entropy(logits.float().reshape(-1, NUM_CLASSES), yb.repeat_interleave(NUM_DIR))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach()
            step += 1
        torch.cuda.synchronize()
        dt = time.time() - t0
        epoch_times.append(dt)
        train_loss = (loss_sum / steps_per_epoch).item()

        row = [epoch, f"{lr:.5f}", f"{train_loss:.4f}", f"{dt:.2f}", "", ""]
        msg = f"epoch {epoch:3d}/{args.epochs}  lr {lr:.4f}  loss {train_loss:.4f}  {dt:.1f}s"
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            s = summarize(predict(model, xva, args.layout), yva)
            row[4], row[5] = s["acc_single_mean"], s["acc_all8_mean_prob"]
            msg += f"  val single {s['acc_single_mean']:.4f}  all-8 {s['acc_all8_mean_prob']:.4f}"
        log.writerow(row)
        log_f.flush()
        print(msg, flush=True)

    log_f.close()
    torch.save({"model": model.state_dict(), "config": config}, out / "ckpt.pt")

    val = summarize(predict(model, xva, args.layout), yva)
    steady = epoch_times[1:] or epoch_times  # the first epoch includes cuDNN warm-up
    metrics = {
        "val": val,
        "seconds_total": round(time.time() - t_start, 1),
        "seconds_per_epoch": round(sum(steady) / len(steady), 2),
        "peak_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))
    if args.subset:
        per_epoch_full = metrics["seconds_per_epoch"] * 45000 / n
        print(f"estimate for a full run: {per_epoch_full:.1f} s/epoch, {per_epoch_full * 200 / 60:.0f} min for 200 epochs")


if __name__ == "__main__":
    main()
