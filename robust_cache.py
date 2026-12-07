"""Bit-flip faults for the frozen direction modules (report/robust_plan.md).

    python robust_cache.py --run results/pilot_L20_s0

Every bit of every float32 parameter is flipped independently with probability `ber`. The 8
directions own disjoint parameters, so corrupting the whole bank gives each direction its own
independent fault: one corrupted bank yields 8 fault instances.

Each instance (ber, copy, direction) is classified on the test split:
    detectable  at least 1% of its outputs contain NaN or infinity (a trivial check catches it)
    silent      outputs are finite but accuracy fell by 5 points or more
    harmless    everything else
Writes <run>/bitflip.json (every instance) and <run>/bitflip_silent_test.pt (test logits (N, C),
float16, of the silent instances only; these are the ones the voting rules have to deal with).
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from cache_logits import run
from data import NUM_CLASSES, NUM_DIR, load_cifar100, normalize, views
from models import DirectionBank

BERS = ("1e-6", "3e-6", "1e-5")
COPIES = 6


def bitflip_copy(model, ber: float, seed: int):
    bad = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in bad.parameters():
            ints = p.detach().cpu().contiguous().view(-1).view(torch.int32).clone()
            n_bits = ints.numel() * 32
            k = int(torch.poisson(torch.tensor(float(n_bits) * ber), generator=gen).item())
            if k == 0:
                continue
            pos = torch.randint(0, n_bits, (k,), generator=gen)
            idx, bit = pos // 32, pos % 32
            mask = torch.where(bit == 31, torch.tensor(-2**31, dtype=torch.int64), torch.ones(k, dtype=torch.int64) << bit)
            ints[idx] = ints[idx] ^ mask.to(torch.int32)
            p.copy_(ints.view(torch.float32).view(p.shape).to(p.device))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=4321)
    args = ap.parse_args()
    dev = "cuda"
    run_dir = Path(args.run)
    layout = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["layout"]
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ckpt = torch.load(run_dir / "ckpt.pt", map_location=dev, weights_only=True)
    model = DirectionBank(NUM_DIR, NUM_CLASSES).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model"])
    model.eval()
    params_per_module = sum(p.numel() for p in model.parameters()) // NUM_DIR

    x_u8, y = load_cifar100(device=dev)["test"]
    x = normalize(x_u8)
    clean = run(model, lambda a, b: views(x[a:b], layout), len(x))
    clean_acc = (clean.argmax(-1) == y[:, None]).float().mean(0)

    instances, silent = [], {}
    for bi, ber in enumerate(BERS):
        for k in range(COPIES):
            bad = bitflip_copy(model, float(ber), args.seed + 100 * bi + k).eval()
            z = run(bad, lambda a, b: views(x[a:b], layout), len(x))
            finite = torch.isfinite(z).all(-1)                                        # (N, 8)
            zc = torch.nan_to_num(z, nan=0.0, posinf=3e4, neginf=-3e4).clamp(-3e4, 3e4)
            p = zc.softmax(-1)
            for d in range(NUM_DIR):
                f = finite[:, d]
                nonfinite = 1 - f.float().mean().item()
                if f.any():
                    acc = (p[f, d].argmax(-1) == y[f]).float().mean().item()
                    conf = p[f, d].max(-1).values.mean().item()
                else:
                    acc, conf = float("nan"), float("nan")
                if nonfinite >= 0.01:
                    cat = "detectable"
                elif acc <= clean_acc[d].item() - 0.05:
                    cat = "silent"
                else:
                    cat = "harmless"
                key = f"{ber}_{k}_{d}"
                instances.append({"key": key, "ber": ber, "copy": k, "direction": d, "nonfinite": round(nonfinite, 4),
                                  "acc_finite": None if acc != acc else round(acc, 4),
                                  "conf_finite": None if conf != conf else round(conf, 4),
                                  "clean_acc": round(clean_acc[d].item(), 4), "category": cat})
                if cat == "silent":
                    silent[key] = zc[:, d].half().cpu()
    out = {"params_per_module": params_per_module, "bits_per_module": params_per_module * 32, "instances": instances}
    (run_dir / "bitflip.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    torch.save(silent, run_dir / "bitflip_silent_test.pt")
    for ber in BERS:
        rows = [i for i in instances if i["ber"] == ber]
        n = len(rows)
        cnt = {c: sum(1 for i in rows if i["category"] == c) for c in ("harmless", "detectable", "silent")}
        sil = [(i["acc_finite"], i["conf_finite"]) for i in rows if i["category"] == "silent"]
        print(f"ber {ber}: about {params_per_module * 32 * float(ber):.0f} flips per module; of {n} instances: "
              f"harmless {cnt['harmless']}, detectable {cnt['detectable']}, silent {cnt['silent']}; "
              f"silent (accuracy, mean max-prob): {[(round(a, 2), round(c, 2)) for a, c in sil]}", flush=True)


if __name__ == "__main__":
    main()
