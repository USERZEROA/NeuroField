"""Does an ordinary whole-image network survive the weight fault that the 8-module system survives?

    python fault_mono.py

Applies the F4 fault of PROPOSAL.md (p <- p + sigma * |p| * N(0,1), sigma = 1) to a fraction of the
whole-image network's parameters and reports test accuracy. Two ways of choosing the fraction:
  random      a random share of all individual weights
  structured  the same share of output channels in every layer (closest to "one module of eight")
The 8-module numbers come from results/pilot_L20_s0/eval.json (1, 2 or 3 of 8 modules faulty).
Writes results/fault_mono.json.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch

from data import NUM_CLASSES, load_cifar100, normalize
from models import DirectionBank

DEV = "cuda"
FRACTIONS = (1 / 32, 1 / 16, 1 / 8, 2 / 8, 3 / 8)
SEEDS = range(5)


@torch.no_grad()
def accuracy(model, x_u8, y, batch=1000):
    model.eval()
    hit = 0
    for i in range(0, len(x_u8), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(normalize(x_u8[i:i + batch])[:, None])[:, 0].float()
        hit += (torch.nan_to_num(logits).argmax(-1) == y[i:i + batch]).sum().item()
    return hit / len(x_u8)


def perturbed(model, fraction: float, mode: str, seed: int, sigma: float = 1.0):
    bad = copy.deepcopy(model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for p in bad.parameters():
            noise = torch.randn(p.shape, generator=gen)
            if mode == "random":
                pick = torch.rand(p.shape, generator=gen) < fraction
            else:  # the same share of output channels (first dimension) in every tensor
                k = max(1, round(fraction * p.shape[0]))
                idx = torch.randperm(p.shape[0], generator=gen)[:k]
                pick = torch.zeros(p.shape, dtype=torch.bool)
                pick[idx] = True
            p.add_((sigma * p.abs().cpu() * noise * pick).to(p.device, p.dtype))
    return bad


def main():
    run = Path("results/grow_mono32_s0")
    model = DirectionBank(1, NUM_CLASSES).to(DEV).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(run / "ckpt.pt", map_location=DEV, weights_only=True)["model"])
    xt, yt = load_cifar100(device=DEV)["test"]
    out = {"clean": accuracy(model, xt, yt), "random": {}, "structured": {}}
    print(f"whole-image network, clean: {100 * out['clean']:.1f}%")
    for mode in ("random", "structured"):
        for f in FRACTIONS:
            accs = [accuracy(perturbed(model, f, mode, s), xt, yt) for s in SEEDS]
            out[mode][f"{f:.5f}"] = {"mean": sum(accs) / len(accs), "min": min(accs), "max": max(accs)}
            print(f"  {mode:10s} share {f:.3f}: {100 * sum(accs) / len(accs):5.1f}%  (min {100 * min(accs):.1f}, max {100 * max(accs):.1f})")
    ev = json.loads(Path("results/pilot_L20_s0/eval.json").read_text(encoding="utf-8"))["calibration"]["raw"]["conditions"]
    out["bank"] = {"clean": {"mean_decision": ev["clean"]["acc_all8_D1"], "vote_decision": ev["clean"]["acc_all8_D2"]}}
    for m in (1, 2, 3):
        c = ev[f"f4_weight_m{m}"]
        out["bank"][f"{m}_of_8"] = {"mean_decision": c["acc_all8_D1"], "vote_decision": c["acc_all8_D2"]}
        print(f"  8 modules, {m} faulty, all awake: mean decision {100 * c['acc_all8_D1']:.1f}%, vote decision {100 * c['acc_all8_D2']:.1f}%")
    Path("results/fault_mono.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
