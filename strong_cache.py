"""Run the frozen strong bank once per condition and store the logits (report/tmlr_plan.md, E1a).

    python strong_cache.py --run results/strong_r18_s0

Writes <run>/logits_val.pt and <run>/logits_test.pt in the format of cache_logits.py, without the
occlusion conditions (every member sees the whole image, so a patch would hit all of them):
    y, clean, f1_zero, f2_noise, f4_weight      logits (N, 8, C), float16 on disk
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data import NUM_CLASSES, NUM_DIR, load_cifar100, normalize
from faults import perturbed_copy
from strong_models import ResNetBank
from strong_train import full_views


@torch.no_grad()
def run(model, v_fn, n, batch=500):
    model.eval()
    out = []
    for i in range(0, n, batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(v_fn(i, min(i + batch, n))).float())
    return torch.cat(out)


def load_bank(run_dir: Path, dev: str = "cuda") -> ResNetBank:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    ckpt = torch.load(run_dir / "ckpt.pt", map_location=dev, weights_only=True)
    model = ResNetBank(NUM_DIR, NUM_CLASSES, cfg["width"]).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model"])
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, required=True)
    ap.add_argument("--seed", type=int, default=1234, help="seed for noise inputs and weight noise")
    args = ap.parse_args()
    dev = "cuda"
    run_dir = Path(args.run)
    model = load_bank(run_dir, dev)
    bad_model = perturbed_copy(model, sigma=1.0, seed=args.seed).eval()
    data = load_cifar100(device=dev)
    for split in ("val", "test"):
        x_u8, y = data[split]
        n = len(x_u8)
        x = normalize(x_u8)
        gen = torch.Generator(device=dev).manual_seed(args.seed + (0 if split == "val" else 1))
        clean_views = lambda a, b: full_views(x[a:b])
        store = {"y": y.cpu()}
        store["clean"] = run(model, clean_views, n)
        store["f1_zero"] = run(model, lambda a, b: torch.zeros(b - a, NUM_DIR, 3, 32, 32, device=dev), n)
        store["f2_noise"] = run(model, lambda a, b: torch.randn(b - a, NUM_DIR, 3, 32, 32, device=dev, generator=gen), n)
        store["f4_weight"] = run(bad_model, clean_views, n)
        for k, v in list(store.items()):
            if v.dtype == torch.float32:
                bad = (~torch.isfinite(v)).sum().item()
                if bad:
                    print(f"  {split}/{k}: {bad} non-finite logits replaced", flush=True)
                store[k] = torch.nan_to_num(v, nan=0.0, posinf=3e4, neginf=-3e4).clamp(-3e4, 3e4).half().cpu()
        torch.save(store, run_dir / f"logits_{split}.pt")
        print(f"{split}: n={n} cached", flush=True)       # accuracies are read later, by the locate step


if __name__ == "__main__":
    main()
