"""Run the frozen modules once per condition and store the logits (PROPOSAL.md step 4).

    python cache_logits.py --run results/pilot_L20_s0

Writes <run>/logits_val.pt and <run>/logits_test.pt, each a dict with
    y            (N,) labels
    clean        (N, 8, C) logits on clean inputs
    f1_zero      (N, 8, C) every direction's view replaced by zeros (after normalisation)
    f2_noise     (N, 8, C) every direction's view replaced by N(0, 1) noise
    f4_weight    (N, 8, C) every direction's weights perturbed (sigma = 1.0)
    f5_<size>_<content>_<where>        (N, 8, C) image occluded, then viewed by all directions
    f5_<size>_<content>_<where>_hit    (N, 8) bool, directions whose view contains the patch
Logits are float16 on disk. Per-sample choice of WHICH modules are faulty happens later,
in evaluate.py, by mixing these tensors with the clean ones.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data import NUM_CLASSES, NUM_DIR, load_cifar100, normalize, views
from faults import occlude, occlusion_hits, perturbed_copy
from models import DirectionBank

OCC_SIZES = (6, 10)
OCC_CONTENTS = ("zero", "noise")
OCC_WHERE = ("random", "center")


@torch.no_grad()
def run(model, v_fn, n, batch=1000):
    """v_fn(start, stop) -> views (B, 8, 3, L, L). Returns float32 logits (N, 8, C)."""
    model.eval()
    out = []
    for i in range(0, n, batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(v_fn(i, min(i + batch, n))).float())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, required=True)
    ap.add_argument("--seed", type=int, default=1234, help="seed for noise inputs, occlusion positions, weight noise")
    args = ap.parse_args()

    dev = "cuda"
    run_dir = Path(args.run)
    layout = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["layout"]
    # early checkpoints stored torch.__version__ (a TorchVersion object) in their config
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ckpt = torch.load(run_dir / "ckpt.pt", map_location=dev, weights_only=True)
    model = DirectionBank(NUM_DIR, NUM_CLASSES).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model"])
    model.eval()
    bad_model = perturbed_copy(model, sigma=1.0, seed=args.seed).eval()

    data = load_cifar100(device=dev)
    for split in ("val", "test"):
        x_u8, y = data[split]
        n = len(x_u8)
        x = normalize(x_u8)
        gen = torch.Generator(device=dev).manual_seed(args.seed + (0 if split == "val" else 1))
        store = {"y": y.cpu()}

        clean_views = lambda a, b: views(x[a:b], layout)
        store["clean"] = run(model, clean_views, n)
        store["f1_zero"] = run(model, lambda a, b: torch.zeros(b - a, NUM_DIR, 3, layout, layout, device=dev), n)
        store["f2_noise"] = run(
            model, lambda a, b: torch.randn(b - a, NUM_DIR, 3, layout, layout, device=dev, generator=gen), n)
        store["f4_weight"] = run(bad_model, clean_views, n)

        for size in OCC_SIZES:
            for content in OCC_CONTENTS:
                for where in OCC_WHERE:
                    if where == "random":
                        pos = torch.randint(0, 32 - size + 1, (n, 2), device=dev, generator=gen)
                    else:
                        pos = torch.full((n, 2), (32 - size) // 2, device=dev)
                    x_occ = occlude(x, size, content, pos, gen)
                    key = f"f5_{size}_{content}_{where}"
                    store[key] = run(model, lambda a, b: views(x_occ[a:b], layout), n)
                    store[key + "_hit"] = occlusion_hits(layout, size, pos).cpu()

        for k, v in list(store.items()):
            if v.dtype == torch.float32:
                bad = (~torch.isfinite(v)).sum().item()
                if bad:
                    print(f"  {split}/{k}: {bad} non-finite logits replaced by 0", flush=True)
                # float16 tops out near 6.5e4; a perturbed module can produce larger logits
                store[k] = torch.nan_to_num(v, nan=0.0, posinf=3e4, neginf=-3e4).clamp(-3e4, 3e4).half().cpu()
        torch.save(store, run_dir / f"logits_{split}.pt")
        acc = (store["clean"].float().softmax(-1).mean(1).argmax(-1) == store["y"]).float().mean().item()
        print(f"{split}: n={n}  conditions={sum(1 for k in store if k != 'y' and not k.endswith('_hit'))}"
              f"  clean all-8 accuracy={acc:.4f}", flush=True)


if __name__ == "__main__":
    main()
