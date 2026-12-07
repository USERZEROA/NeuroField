"""Decision rules at a fixed number of asked members, under per-image faults (report/tmlr_plan.md, E2, A2).

    python agg_eval.py --out results/tmlr_agg_weak.json results/pilot_L20_s0 results/pilot_L20_s1 results/pilot_L20_s2

For every run, calibration, fault condition and k in (3, 5, 8): ask k random members and decide with
    mean      argmax of the mean probability
    vote      plurality of hard votes, ties broken by the mean
    median    class-wise median of the probabilities
    trimmed   class-wise mean after dropping the highest and the lowest value
    geomean   product of the probabilities
    capX      mean after capping every probability at X (the dial between `mean` and a vote-like rule)
    loo       drop the member that diverges most from the mean of the others (KL), then mean
    oracle    mean of the asked members that are not faulty (upper bound; knows the fault mask)
Conditions are those of bank_eval.py: clean, and 1 to 3 faulty members per image for the five families.
Accuracy is averaged over 5 random choices of the asked members per image; differences to `mean` and to
`vote` come with paired bootstrap 95% intervals over test images.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import torch
import torch.nn.functional as F

import signals as S
from bank_eval import FAULT_M, REPEATS, fault_tensors, load_store, temperatures, to_probs
from faults import choose_faulty

DEV = "cuda"
K_LIST = (3, 5, 8)
CAPS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
RULES = ["mean", "vote", "median", "trimmed", "geomean"] + [f"cap{c}" for c in CAPS] + ["loo", "oracle"]
EPS = 1e-12


def decide(p: torch.Tensor, bad: torch.Tensor) -> dict:
    """p (B, R, k, C) probabilities of the asked members, bad (B, R, k) bool. Returns rule -> prediction (B, R)."""
    k, c = p.shape[2], p.shape[3]
    mean = p.mean(2)
    out = {"mean": mean.argmax(-1)}
    votes = F.one_hot(p.argmax(-1), c).sum(2).to(p.dtype)
    out["vote"] = (votes + 0.999 * mean).argmax(-1)
    srt = p.sort(dim=2).values
    med = srt[:, :, k // 2] if k % 2 else 0.5 * (srt[:, :, k // 2 - 1] + srt[:, :, k // 2])
    out["median"] = med.argmax(-1)
    out["trimmed"] = srt[:, :, 1:k - 1].mean(2).argmax(-1)
    logp = p.clamp_min(EPS).log()
    out["geomean"] = logp.sum(2).argmax(-1)
    for cap in CAPS:
        out[f"cap{cap}"] = p.clamp(max=cap).mean(2).argmax(-1)
    total = p.sum(2, keepdim=True)
    others = ((total - p) / (k - 1)).clamp_min(EPS)
    kl = (p * (logp - others.log())).sum(-1)                         # (B, R, k)
    keep = torch.ones_like(kl).scatter_(2, kl.argmax(2, keepdim=True), 0.0)
    out["loo"] = (p * keep[..., None]).sum(2).argmax(-1)
    w = (~bad).to(p.dtype)
    w = torch.where(w.sum(2, keepdim=True) > 0, w, torch.ones_like(w))
    out["oracle"] = (p * w[..., None]).sum(2).argmax(-1)
    return out


@torch.no_grad()
def condition_table(probs, mask, y, orders, chunk: int) -> dict:
    """k -> rule -> per-sample accuracy (N,), averaged over the R choices of asked members."""
    n = len(y)
    res = {k: {r: [] for r in RULES} for k in K_LIST}
    for i in range(0, n, chunk):
        pc, mc, yc, oc = probs[i:i + chunk], mask[i:i + chunk], y[i:i + chunk], orders[i:i + chunk]
        b, d, c = pc.shape
        for k in K_LIST:
            idx = oc[:, :, :k]                                                         # (b, R, k)
            p = pc[:, None].expand(b, REPEATS, d, c).gather(2, idx[..., None].expand(b, REPEATS, k, c))
            bad = mc[:, None].expand(b, REPEATS, d).gather(2, idx)
            for r, pred in decide(p, bad).items():
                res[k][r].append((pred == yc[:, None]).float().mean(1))
    return {k: {r: torch.cat(v) for r, v in rr.items()} for k, rr in res.items()}


def boot(diff: torch.Tensor, n_boot: int = 300, seed: int = 0) -> list:
    n = len(diff)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    idx = torch.randint(0, n, (n_boot, n), device=DEV, generator=gen)
    means = diff[idx].mean(1)
    lo, hi = torch.quantile(means, torch.tensor([0.025, 0.975], device=DEV)).tolist()
    return [round(100 * diff.mean().item(), 2), round(100 * lo, 2), round(100 * hi, 2)]


@torch.no_grad()
def run_one(run_dir: Path) -> dict:
    test = load_store(run_dir, "test")
    y = test["y"]
    n, d, c = test["clean"].shape
    chunk = 2000 if c <= 100 else 200
    orders = S.make_orders(n, REPEATS, d, torch.Generator(device=DEV).manual_seed(2027), DEV)
    out = {}
    for calib, t in temperatures(run_dir).items():
        clean = to_probs(test["clean"], t)
        faulty = fault_tensors(test, t, seed=23)
        gen = torch.Generator(device=DEV).manual_seed(31)
        conds = [("clean", clean, torch.zeros(n, d, dtype=torch.bool, device=DEV))]
        for fam, pf in faulty.items():
            for m in FAULT_M:
                mask = choose_faulty(n, d, m, gen, DEV)
                conds.append((f"{fam}_m{m}", torch.where(mask[..., None], pf, clean), mask))
        block = {}
        for name, probs, mask in conds:
            table = condition_table(probs, mask, y, orders, chunk)
            block[name] = {str(k): {r: {"acc": round(100 * v.mean().item(), 2), "d_mean": boot(v - table[k]["mean"]),
                                        "d_vote": boot(v - table[k]["vote"])} for r, v in rr.items()} for k, rr in table.items()}
        out[calib] = block
        print(f"{run_dir.name} [{calib}] done", flush=True)
    return out


def digest(data: dict):
    runs = list(data)
    for calib in ("raw", "temp"):
        for k in K_LIST:
            print(f"\n[{calib}] ask {k}: accuracy in %, mean over {len(runs)} run(s)")
            shown = ["mean", "vote", "median", "trimmed", "geomean", "cap0.3", "cap0.5", "cap0.7", "loo", "oracle"]
            print(f"  {'condition':14s} " + " ".join(f"{r:>8s}" for r in shown))
            conds = list(data[runs[0]][calib])
            worst = {r: 0.0 for r in shown if r != "oracle"}
            for name in conds:
                accs = {r: st.mean(data[run][calib][name][str(k)][r]["acc"] for run in runs) for r in RULES}
                best = max(v for r, v in accs.items() if r != "oracle")
                for r in worst:
                    worst[r] = max(worst[r], best - accs[r])
                print(f"  {name:14s} " + " ".join(f"{accs[r]:8.1f}" for r in shown))
            print(f"  {'largest regret':14s} " + " ".join(f"{worst[r]:8.1f}" if r in worst else f"{'':>8s}" for r in shown))
            dial = ["mean"] + [f"cap{c}" for c in reversed(CAPS)]
            for name in ("clean", "f3_sat_m1", "f3_sat_m3", "f1_zero_m3", "f6_perm_m3"):
                vals = [st.mean(data[run][calib][name][str(k)][r]["acc"] for run in runs) for r in dial]
                print(f"  dial {name:12s} cap 1.0 -> 0.2: " + " ".join(f"{v:5.1f}" for v in vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = {Path(r).name: run_one(Path(r)) for r in args.runs}
    Path(args.out).write_text(json.dumps(data), encoding="utf-8")
    digest(data)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
