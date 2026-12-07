"""Cache the outputs of a bank of 8 pretrained torchvision models on ImageNetV2 (report/tmlr_plan.md, E1b).

    python imnet_cache.py --bank weak
    python imnet_cache.py --bank strong

Writes results/imnet_<bank>/logits_val.pt and logits_test.pt in the format of cache_logits.py:
    y            (N,) labels
    clean        (N, 8, 1000) logits on clean inputs
    f1_zero      (N, 8, 1000) the member's input is all zeros (after normalisation)
    f2_noise     (N, 8, 1000) the member's input is N(0, 1) noise
    f4_weight    (N, 8, 1000) the member's weights perturbed, p + |p| * N(0, 1) (faults.perturbed_copy, sigma 1)
Logits are float16 on disk; non-finite values are handled as in cache_logits.py (nan -> 0, clamp to +-3e4).
Also writes config.json with, per member, the clean top-1 accuracy on both splits and the mean
max-probability on the validation split. Nothing else is computed on the test split here: which
members are faulty, and every comparison between rules, belongs to the later evaluation.

Inference is plain float32 (no autocast), one model on the GPU at a time, small batches: the GPU is shared.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torchvision
from torchvision import models

import imnet_data
from faults import perturbed_copy

DEV = "cuda"
NOISE_SEED = 1234          # + 0 (val) or 1 (test), + 1000 * member index, so every member gets its own noise
F4_SEED = 1234
BANKS = {
    "strong": [("resnet50", "ResNet50_Weights.IMAGENET1K_V2"), ("resnet101", "ResNet101_Weights.IMAGENET1K_V2"),
               ("resnext50_32x4d", "ResNeXt50_32X4D_Weights.IMAGENET1K_V2"), ("wide_resnet50_2", "Wide_ResNet50_2_Weights.IMAGENET1K_V2"),
               ("regnet_y_3_2gf", "RegNet_Y_3_2GF_Weights.IMAGENET1K_V2"), ("convnext_tiny", "ConvNeXt_Tiny_Weights.IMAGENET1K_V1"),
               ("swin_t", "Swin_T_Weights.IMAGENET1K_V1"), ("vit_b_16", "ViT_B_16_Weights.IMAGENET1K_V1")],
    "weak": [("alexnet", "AlexNet_Weights.IMAGENET1K_V1"), ("squeezenet1_1", "SqueezeNet1_1_Weights.IMAGENET1K_V1"),
             ("shufflenet_v2_x0_5", "ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1"), ("mnasnet0_5", "MNASNet0_5_Weights.IMAGENET1K_V1"),
             ("googlenet", "GoogLeNet_Weights.IMAGENET1K_V1"), ("resnet18", "ResNet18_Weights.IMAGENET1K_V1"),
             ("vgg11_bn", "VGG11_BN_Weights.IMAGENET1K_V1"), ("mobilenet_v2", "MobileNet_V2_Weights.IMAGENET1K_V1")],
}
BATCH = {"vgg11_bn": 16, "wide_resnet50_2": 20, "resnet101": 20, "vit_b_16": 25, "resnet50": 32, "resnext50_32x4d": 32,
         "regnet_y_3_2gf": 32, "convnext_tiny": 32, "swin_t": 32}
KEYS = ("clean", "f1_zero", "f2_noise", "f4_weight")


def wait_for_memory(min_free_mib: int = 1800, timeout_s: int = 1800) -> float:
    """The GPU is shared with other jobs: wait until enough memory is free (or give up waiting and go on)."""
    t0 = time.time()
    while True:
        free = torch.cuda.mem_get_info()[0] / 2**20
        if free >= min_free_mib or time.time() - t0 > timeout_s:
            return free
        time.sleep(20)


@torch.inference_mode()
def infer(model, x_fn, n: int, batch: int) -> torch.Tensor:
    """x_fn(start, stop) -> normalised inputs on the GPU. Returns float32 logits (N, 1000) on the CPU."""
    out = []
    for i in range(0, n, batch):
        out.append(model(x_fn(i, min(i + batch, n))).float().cpu())
    return torch.cat(out)


def member_outputs(name: str, wid: str, mi: int, data: dict) -> tuple[dict, dict]:
    batch = BATCH.get(name, 50)
    weights = models.get_weight(wid)
    model = models.get_model(name, weights=weights, progress=False).eval()
    n_params = sum(p.numel() for p in model.parameters())
    bad = perturbed_copy(model, sigma=1.0, seed=F4_SEED).eval()            # built on the CPU, moved to the GPU later
    free = wait_for_memory()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = {s: {} for s in data}
    model.to(DEV)
    with torch.inference_mode():
        z0 = model(torch.zeros(2, 3, 224, 224, device=DEV)).float().cpu()
    for split, (x, _) in data.items():
        n = len(x)
        out[split]["clean"] = infer(model, lambda a, b: imnet_data.normalize(x[a:b].to(DEV)), n, batch)
        out[split]["f1_zero"] = z0[:1].expand(n, -1).clone()               # the same all-zero input for every image
        gen = torch.Generator(device=DEV).manual_seed(NOISE_SEED + (0 if split == "val" else 1) + 1000 * mi)
        out[split]["f2_noise"] = infer(model, lambda a, b: torch.randn(b - a, 3, 224, 224, device=DEV, generator=gen), n, batch)
    model.to("cpu")
    del model
    torch.cuda.empty_cache()
    bad.to(DEV)
    for split, (x, _) in data.items():
        out[split]["f4_weight"] = infer(bad, lambda a, b: imnet_data.normalize(x[a:b].to(DEV)), len(x), batch)
    bad.to("cpu")
    del bad
    torch.cuda.empty_cache()

    info = {"name": name, "weights": wid, "num_params": n_params, "batch": batch,
            "official_acc1_imagenet_val": weights.meta["_metrics"]["ImageNet-1K"]["acc@1"],
            "zero_input_rows_max_abs_diff": (z0[0] - z0[1]).abs().max().item(),
            "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20), "free_gpu_mib_at_start": round(free),
            "seconds": round(time.time() - t0, 1),
            "nonfinite": {s: {k: int((~torch.isfinite(out[s][k])).sum()) for k in KEYS} for s in data}}
    # the only statistics computed here: clean accuracy on both splits, clean mean max-probability on validation
    for split, (_, y) in data.items():
        info[f"clean_acc_{split}"] = round((out[split]["clean"].argmax(-1) == y).float().mean().item(), 4)
    info["clean_mean_max_prob_val"] = round(out["val"]["clean"].softmax(-1).max(-1).values.mean().item(), 4)
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True, choices=sorted(BANKS))
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    out_dir = Path("results") / f"imnet_{args.bank}"
    part_dir = out_dir / "members"
    part_dir.mkdir(parents=True, exist_ok=True)
    data = {s: imnet_data.load(s) for s in ("val", "test")}
    infos = []
    for mi, (name, wid) in enumerate(BANKS[args.bank]):
        part = part_dir / f"{mi}_{name}.pt"
        if part.exists():                                    # resume after an interruption
            infos.append(torch.load(part, map_location="cpu", weights_only=True)["info"])
            print(f"[{mi}] {name}: already cached", flush=True)
            continue
        out, info = member_outputs(name, wid, mi, data)
        torch.save({"info": info, "out": {s: {k: v.half() if torch.isfinite(v).all() and v.abs().max() < 6e4 else v
                                              for k, v in d.items()} for s, d in out.items()}}, part)
        infos.append(info)
        print(f"[{mi}] {name}: val {100 * info['clean_acc_val']:.1f}%  test {100 * info['clean_acc_test']:.1f}%  "
              f"mean max-prob (val) {info['clean_mean_max_prob_val']:.3f}  params {info['num_params'] / 1e6:.1f}M  "
              f"peak GPU {info['peak_gpu_mib']} MiB  {info['seconds']:.0f}s  non-finite {info['nonfinite']}", flush=True)

    replaced = {}
    for split, (_, y) in data.items():
        store = {"y": y.clone()}
        for k in KEYS:
            cols = []
            for mi, (name, _) in enumerate(BANKS[args.bank]):
                cols.append(torch.load(part_dir / f"{mi}_{name}.pt", map_location="cpu", weights_only=True)["out"][split][k].float())
            v = torch.stack(cols, dim=1)                                                   # (N, 8, 1000)
            bad = (~torch.isfinite(v)).sum().item()
            replaced[f"{split}/{k}"] = bad
            if bad:
                print(f"  {split}/{k}: {bad} non-finite logits replaced by 0", flush=True)
            # float16 tops out near 6.5e4; a perturbed model can produce larger logits
            store[k] = torch.nan_to_num(v, nan=0.0, posinf=3e4, neginf=-3e4).clamp(-3e4, 3e4).half().cpu()
        torch.save(store, out_dir / f"logits_{split}.pt")
        print(f"{split}: n={len(y)}  " + "  ".join(f"{k} {tuple(store[k].shape)} {store[k].dtype}" for k in KEYS), flush=True)

    config = {
        "bank": args.bank, "dataset": "ImageNetV2 matched-frequency", "source": imnet_data.SOURCE_URL,
        "split": "inside each class, file names sorted as strings; first 2 = validation, other 8 = test",
        "val_size": len(data["val"][1]), "test_size": len(data["test"][1]), "num_classes": 1000,
        "preprocess": "RGB; resize shorter side to 256 (bilinear, antialiased); centre crop 224; ImageNet mean/std; same for all models",
        "inference": "float32, no autocast, eval mode", "noise_seed": NOISE_SEED,
        "noise_seed_rule": "seed + (0 for val, 1 for test) + 1000 * member index", "f4_seed": F4_SEED, "f4_sigma": 1.0,
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__), "gpu": torch.cuda.get_device_name(0),
        "nonfinite_replaced": replaced, "members": infos,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for p in part_dir.glob("*.pt"):
        p.unlink()
    part_dir.rmdir()
    print(f"wrote {out_dir}/logits_val.pt, logits_test.pt, config.json", flush=True)


if __name__ == "__main__":
    main()
