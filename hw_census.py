"""Bit flips in stored weights under different storage and compute precisions (report/tmlr_plan.md, E4, A7).

    python hw_census.py --seeds 0 1 2                    # every part; finished parts are skipped (--force redoes them)
    python hw_census.py --seeds 0 --parts check          # reproduce three copies of the existing bitflip.json

Parts (each writes <run>/hw_part_<name>.json; logits of silent instances go to <run>/hw_silent_<cond>.pt,
fault-free logits of every condition to <run>/hw_clean_<cond>.pt, both float16):
    fp32    float32 storage, float32 compute, the SAME corrupted copies as robust_cache.py (bitflip.json is
            float32 storage with bf16 compute), each also run with range restriction (cond "fp32_ranger")
    fp16    float16 storage and compute
    int8    int8 convolution and classifier weights (per-module, per-tensor symmetric), float32 compute
    attrib  exactly 4 flips per module restricted to one group of bits, or to bit 30 of one group of layers
Every instance is one module of one corrupted copy, classified on the test split like robust_cache.py.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

import hw_faults as H
from data import NUM_DIR, load_cifar100, normalize

BERS32 = ("1e-6", "3e-6", "1e-5")
BERS_LOW = ("1e-6", "1e-5", "1e-4", "1e-3")
COPIES = 6
SEED32, SEED16, SEED8, SEED_ATTR = 4321, 5321, 6321, 9000   # SEED32 is robust_cache.py's default
N_ATTR_FLIPS = 4
RANGER_IMAGES = 5000


def per_dir_acc(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (z.argmax(-1) == y[:, None]).float().mean(0)


def all8_acc(z: torch.Tensor, y: torch.Tensor) -> float:
    return (z.softmax(-1).mean(1).argmax(-1) == y).float().mean().item()


def clean_block(z: torch.Tensor, y: torch.Tensor) -> dict:
    return {"acc": [round(v, 4) for v in per_dir_acc(z, y).tolist()], "acc_all8": round(all8_acc(z, y), 4),
            "conf": round(z.softmax(-1).max(-1).values.mean().item(), 4), "nonfinite": int((~torch.isfinite(z)).sum().item())}


def save_part(run: Path, name: str, payload: dict) -> None:
    (run / f"hw_part_{name}.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")


def report(tag: str, rows: list[dict]) -> None:
    cnt = {c: sum(1 for r in rows if r["category"] == c) for c in ("harmless", "detectable", "silent")}
    conf = [r["conf_finite"] for r in rows if r["category"] == "silent"]
    print(f"   {tag}: harmless {cnt['harmless']}, detectable {cnt['detectable']}, silent {cnt['silent']} of {len(rows)}"
          + (f"; silent mean max-prob {[round(c, 2) for c in sorted(conf)]}" if conf and len(conf) <= 16 else
             f"; silent mean max-prob median {sorted(conf)[len(conf) // 2]:.2f}" if conf else ""), flush=True)


def part_check(run: Path, model, layout, x, y) -> None:
    """bf16 compute with robust_cache.py's seeds must reproduce bitflip.json."""
    meta = {i["key"]: i for i in json.loads((run / "bitflip.json").read_text(encoding="utf-8"))["instances"]}
    acc = per_dir_acc(H.run_bank(model, x, layout, "bf16"), y)
    same = total = 0
    worst = 0.0
    for bi, ber, k in ((0, "1e-6", 0), (1, "3e-6", 3), (2, "1e-5", 5)):
        bad = H.bitflip_copy(model, float(ber), SEED32 + 100 * bi + k).eval()
        rows, _ = H.classify(H.run_bank(bad, x, layout, "bf16"), y, acc)
        for r in rows:
            old = meta[f"{ber}_{k}_{r['direction']}"]
            total += 1
            same += r["category"] == old["category"]
            if r["acc_finite"] is not None and old["acc_finite"] is not None:
                worst = max(worst, abs(r["acc_finite"] - old["acc_finite"]))
            worst = max(worst, abs(r["nonfinite"] - old["nonfinite"]))
    print(f"   check against bitflip.json: same category {same}/{total}; largest difference in accuracy or non-finite share {worst:.4f}", flush=True)


def part_fp32(run: Path, model, layout, x, y, x_train) -> None:
    bounds = H.ranger_bounds(model, x_train[:RANGER_IMAGES], layout)
    post = H.ranger_post(bounds)
    clean = H.run_bank(model, x, layout, "fp32")
    clean_r = H.run_bank(model, x, layout, "fp32", post)
    acc, acc_r = per_dir_acc(clean, y), per_dir_acc(clean_r, y)
    inst, silent = [], {"fp32": {}, "fp32_ranger": {}}
    for bi, ber in enumerate(BERS32):
        for k in range(COPIES):
            bad = H.bitflip_copy(model, float(ber), SEED32 + 100 * bi + k).eval()
            for cond, hook, ref in (("fp32", None, acc), ("fp32_ranger", post, acc_r)):
                rows, zc = H.classify(H.run_bank(bad, x, layout, "fp32", hook), y, ref)
                for r in rows:
                    key = f"{ber}_{k}_{r['direction']}"
                    inst.append({"cond": cond, "key": key, "ber": ber, "copy": k, **r})
                    if r["category"] == "silent":
                        silent[cond][key] = zc[:, r["direction"]].half().cpu()
        for cond in ("fp32", "fp32_ranger"):
            report(f"{cond} ber {ber}", [i for i in inst if i["cond"] == cond and i["ber"] == ber])
    n_par = sum(p.numel() for p in model.parameters()) // NUM_DIR
    save_part(run, "fp32", {"bits_per_module": n_par * 32, "bers": list(BERS32), "copies": COPIES,
                            "clean": {"fp32": clean_block(clean, y), "fp32_ranger": clean_block(clean_r, y)},
                            "ranger_bounds": [[round(v, 3) for v in row] for row in bounds.tolist()], "instances": inst})
    for cond, zz in (("fp32", clean), ("fp32_ranger", clean_r)):
        torch.save(H.clamp_logits(zz).half().cpu(), run / f"hw_clean_{cond}.pt")
        torch.save(silent[cond], run / f"hw_silent_{cond}.pt")
    print(f"   fault-free: float32 single {acc.mean():.4f} all-8 {all8_acc(clean, y):.4f}; with range restriction "
          f"single {acc_r.mean():.4f} all-8 {all8_acc(clean_r, y):.4f}", flush=True)


def part_fp16(run: Path, model, layout, x, y) -> None:
    mh = copy.deepcopy(model).half()
    clean = H.run_bank(mh, x, layout, "fp16")
    acc = per_dir_acc(clean, y)
    inst, silent = [], {}
    for bi, ber in enumerate(BERS_LOW):
        for k in range(COPIES):
            bad = H.flip_fp16(mh, float(ber), SEED16 + 100 * bi + k).eval()
            rows, zc = H.classify(H.run_bank(bad, x, layout, "fp16"), y, acc)
            for r in rows:
                key = f"{ber}_{k}_{r['direction']}"
                inst.append({"cond": "fp16", "key": key, "ber": ber, "copy": k, **r})
                if r["category"] == "silent":
                    silent[key] = zc[:, r["direction"]].half().cpu()
        report(f"fp16 ber {ber}", [i for i in inst if i["ber"] == ber])
    n_par = sum(p.numel() for p in model.parameters()) // NUM_DIR
    save_part(run, "fp16", {"bits_per_module": n_par * 16, "bers": list(BERS_LOW), "copies": COPIES,
                            "clean": {"fp16": clean_block(clean, y)}, "instances": inst})
    torch.save(H.clamp_logits(clean).half().cpu(), run / "hw_clean_fp16.pt")
    torch.save(silent, run / "hw_silent_fp16.pt")
    print(f"   fault-free float16: single {acc.mean():.4f} all-8 {all8_acc(clean, y):.4f}", flush=True)


def part_int8(run: Path, model, layout, x, y) -> None:
    qm, state = H.quantize_int8(model)
    clean = H.run_bank(qm, x, layout, "fp32")
    acc = per_dir_acc(clean, y)
    inst, silent = [], {}
    for bi, ber in enumerate(BERS_LOW):
        for k in range(COPIES):
            bad = H.flip_int8(qm, state, float(ber), SEED8 + 100 * bi + k).eval()
            rows, zc = H.classify(H.run_bank(bad, x, layout, "fp32"), y, acc)
            for r in rows:
                key = f"{ber}_{k}_{r['direction']}"
                inst.append({"cond": "int8", "key": key, "ber": ber, "copy": k, **r})
                if r["category"] == "silent":
                    silent[key] = zc[:, r["direction"]].half().cpu()
        report(f"int8 ber {ber}", [i for i in inst if i["ber"] == ber])
    save_part(run, "int8", {"bits_per_module": H.int8_bits_per_module(state), "bers": list(BERS_LOW), "copies": COPIES,
                            "clean": {"int8": clean_block(clean, y)}, "instances": inst})
    torch.save(H.clamp_logits(clean).half().cpu(), run / "hw_clean_int8.pt")
    torch.save(silent, run / "hw_silent_int8.pt")
    print(f"   fault-free int8 weights: single {acc.mean():.4f} all-8 {all8_acc(clean, y):.4f}", flush=True)


def part_attrib(run: Path, model, layout, x, y) -> None:
    acc = per_dir_acc(H.run_bank(model, x, layout, "fp32"), y)
    inst = []
    jobs = [("bits", name, bits, None) for name, bits in H.BIT_GROUPS.items()]
    jobs += [("layers", name, [30], params) for name, params in H.LAYER_GROUPS.items()]
    for ji, (kind, name, bits, params) in enumerate(jobs):
        for k in range(COPIES):
            bad = H.flip_exact(model, N_ATTR_FLIPS, bits, params, SEED_ATTR + 100 * ji + k).eval()
            rows, _ = H.classify(H.run_bank(bad, x, layout, "fp32"), y, acc)
            inst += [{"kind": kind, "group": name, "copy": k, **r} for r in rows]
        report(f"{kind}/{name}", [i for i in inst if i["kind"] == kind and i["group"] == name])
    save_part(run, "attrib", {"flips_per_module": N_ATTR_FLIPS, "copies": COPIES, "bit_groups": H.BIT_GROUPS,
                              "layer_groups": H.LAYER_GROUPS, "instances": inst})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--parts", nargs="+", default=["fp32", "fp16", "int8", "attrib"])
    ap.add_argument("--force", action="store_true", help="redo parts whose result file already exists")
    args = ap.parse_args()
    data = load_cifar100(device=H.DEV)
    x_u8, y = data["test"]
    x = normalize(x_u8)
    x_train = normalize(data["train"][0][:RANGER_IMAGES])
    for s in args.seeds:
        run = Path(f"results/pilot_L20_s{s}")
        model, layout = H.load_bank(run)
        for part in args.parts:
            if part != "check" and not args.force and (run / f"hw_part_{part}.json").exists():
                print(f"seed {s} part {part}: result exists, skipped", flush=True)
                continue
            t0 = time.time()
            print(f"seed {s} part {part}", flush=True)
            if part == "check":
                part_check(run, model, layout, x, y)
            elif part == "fp32":
                part_fp32(run, model, layout, x, y, x_train)
            elif part == "fp16":
                part_fp16(run, model, layout, x, y)
            elif part == "int8":
                part_int8(run, model, layout, x, y)
            elif part == "attrib":
                part_attrib(run, model, layout, x, y)
            print(f"   done in {time.time() - t0:.0f}s, peak GPU memory {torch.cuda.max_memory_allocated() // 2**20} MiB", flush=True)


if __name__ == "__main__":
    main()
