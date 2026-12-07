"""Transient faults in activations (report/tmlr_plan.md, S1).

    python hw_transient.py --seeds 0 1 2          # writes results/hw_transient.json

For every test image one module is faulty: 1, 10 or 100 bits of its post-ReLU activations are flipped
(element uniform over all of the module's post-ReLU activations, bit uniform over the 32 bits of the
float32 value). Compute is float32. Each setting is drawn DRAWS times.

Reported per seed and setting:
  module level   share of images whose faulty module gives non-finite output; share whose (finite) answer
                 changed; accuracy and mean max-probability of the faulty module
  system level   one faulty module per image, k = 3 or 8 random modules asked, mean decision and plurality
                 decision, (a) non-finite outputs replaced as cache_logits.py does, (b) with a non-finite
                 check that drops such an output; and the adaptive hard-vote minus mean-confidence gap of
                 signals.py for (a)
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import torch
import torch.nn.functional as F

import hw_faults as H
import signals as S
from data import NUM_DIR, load_cifar100, normalize
from hw_eval import gap_sv, test_orders

FLIPS = (1, 10, 100)
DRAWS = 3


@torch.no_grad()
def fixed_k(probs: torch.Tensor, valid: torch.Tensor, y: torch.Tensor, orders: torch.Tensor, k: int, chunk: int = 2500):
    """Ask the first k modules of each random order; outputs with valid == False are dropped.
    Returns the accuracy of the mean decision and of the plurality decision (ties broken by the mean)."""
    hit_mean = hit_vote = 0.0
    for a in range(0, len(y), chunk):
        p0, v0, o = probs[a:a + chunk], valid[a:a + chunk], orders[a:a + chunk, :, :k]
        n, d, c = p0.shape
        r = o.shape[1]
        p = p0[:, None].expand(n, r, d, c).gather(2, o[..., None].expand(n, r, k, c))
        w = v0[:, None].expand(n, r, d).gather(2, o).float()
        mean = (p * w[..., None]).sum(2) / w.sum(2, keepdim=True).clamp_min(1)
        votes = (F.one_hot(p.argmax(-1), c).float() * w[..., None]).sum(2)
        yy = y[a:a + chunk, None]
        hit_mean += (mean.argmax(-1) == yy).float().sum().item()
        hit_vote += ((votes + 0.999 * mean).argmax(-1) == yy).float().sum().item()
    tot = len(y) * orders.shape[1]
    return hit_mean / tot, hit_vote / tot


def one_setting(model, layout, x, y, clean, orders, n_flips: int, seed: int) -> dict:
    n = len(y)
    ar = torch.arange(n, device=H.DEV)
    tr = H.Transient(n, layout, n_flips, seed)
    z = H.run_bank(model, x, layout, "fp32", tr.post, begin=tr.begin)
    mask = F.one_hot(tr.module, NUM_DIR).bool()
    other = (z - clean).abs()[~mask]                                     # healthy modules must be untouched
    zf = z[ar, tr.module]
    finite = torch.isfinite(zf).all(-1)
    pf = H.clamp_logits(zf).softmax(-1)
    arg_clean = clean.argmax(-1)[ar, tr.module]
    changed = pf.argmax(-1) != arg_clean
    ok = pf.argmax(-1) == y
    probs = clean.softmax(-1)
    r = {"nonfinite": 1 - finite.float().mean().item(),
         "changed_finite": (changed & finite).float().mean().item(),
         "changed_or_nonfinite": (changed | ~finite).float().mean().item(),
         "module_acc_clean": (arg_clean == y).float().mean().item(),
         "module_acc_fault_finite": ok[finite].float().mean().item() if finite.any() else float("nan"),
         "conf_changed_finite": pf.max(-1).values[changed & finite].mean().item() if (changed & finite).any() else float("nan"),
         "conf_over_09_among_changed_finite": (pf.max(-1).values[changed & finite] > 0.9).float().mean().item() if (changed & finite).any() else float("nan"),
         "healthy_modules_max_abs_diff": other.max().item()}
    probs[ar, tr.module] = pf
    all_ok = torch.ones(n, NUM_DIR, dtype=torch.bool, device=H.DEV)
    checked = ~(mask & ~finite[:, None])
    for k in (3, 8):
        a, b = fixed_k(probs, all_ok, y, orders, k)
        c, d = fixed_k(probs, checked, y, orders, k)
        r[f"k{k}"] = {"mean": a, "vote": b, "mean_checked": c, "vote_checked": d}
    r["adaptive"] = gap_sv(probs, y, orders)
    if n_flips == 1:
        bit, zero = tr.bit[:, 0], tr.was_zero[:, 0]
        bad = changed | ~finite
        by = {}
        for name, bits in H.BIT_GROUPS.items():
            sel = torch.isin(bit, torch.tensor(bits, device=H.DEV))
            by[name] = {"n": int(sel.sum()), "changed_or_nonfinite": bad[sel].float().mean().item(), "nonfinite": (~finite)[sel].float().mean().item()}
        r["by_bit_group"] = by
        r["value_was_zero"] = zero.float().mean().item()
        r["changed_or_nonfinite_if_zero"] = bad[zero].float().mean().item()
        r["changed_or_nonfinite_if_nonzero"] = bad[~zero].float().mean().item()
    return r


def average(rows: list[dict]) -> dict:
    out = {}
    for k, v in rows[0].items():
        if isinstance(v, dict):
            out[k] = average([r[k] for r in rows])
        elif isinstance(v, (int, float)):
            vals = [r[k] for r in rows if r[k] == r[k]]
            out[k] = st.mean(vals) if vals else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    data = load_cifar100(device=H.DEV)
    x_u8, y = data["test"]
    x = normalize(x_u8)
    orders = test_orders()
    out = {"seeds": args.seeds, "flips": list(FLIPS), "draws": DRAWS, "per_seed": {}}
    for s in args.seeds:
        part = Path(f"results/hw_transient_s{s}.json")               # finished seeds are not recomputed
        if part.exists():
            out["per_seed"][str(s)] = json.loads(part.read_text(encoding="utf-8"))
            print(f"seed {s}: result exists, skipped", flush=True)
            continue
        model, layout = H.load_bank(Path(f"results/pilot_L20_s{s}"))
        clean = H.run_bank(model, x, layout, "fp32")
        pc = clean.softmax(-1)
        all_ok = torch.ones(len(y), NUM_DIR, dtype=torch.bool, device=H.DEV)
        ref = {f"k{k}": dict(zip(("mean", "vote"), fixed_k(pc, all_ok, y, orders, k))) for k in (3, 8)}
        ref["adaptive"] = gap_sv(pc, y, orders)
        res = {"fault_free": ref}
        for nf in FLIPS:
            rows = [one_setting(model, layout, x, y, clean, orders, nf, 7000 + 1000 * s + 10 * nf + d) for d in range(DRAWS)]
            res[str(nf)] = average(rows)
            e = res[str(nf)]
            print(f"seed {s}, {nf:3d} flips: non-finite {100 * e['nonfinite']:.2f}%, answer changed (finite) {100 * e['changed_finite']:.2f}%, "
                  f"either {100 * e['changed_or_nonfinite']:.2f}% | k=3 mean {100 * e['k3']['mean']:.2f} vote {100 * e['k3']['vote']:.2f} "
                  f"(fault-free {100 * ref['k3']['mean']:.2f} / {100 * ref['k3']['vote']:.2f}); checked {100 * e['k3']['mean_checked']:.2f} / {100 * e['k3']['vote_checked']:.2f} "
                  f"| k=8 mean {100 * e['k8']['mean']:.2f} vote {100 * e['k8']['vote']:.2f} (fault-free {100 * ref['k8']['mean']:.2f} / {100 * ref['k8']['vote']:.2f}) "
                  f"| adaptive gap {e['adaptive']['gap_pp']:+.2f} (fault-free {ref['adaptive']['gap_pp']:+.2f}) | healthy diff {e['healthy_modules_max_abs_diff']:.1e}", flush=True)
        out["per_seed"][str(s)] = res
        part.write_text(json.dumps(res), encoding="utf-8")
    out["mean"] = average([out["per_seed"][str(s)] for s in args.seeds])
    Path("results/hw_transient.json").write_text(json.dumps(out), encoding="utf-8")
    print("wrote results/hw_transient.json")


if __name__ == "__main__":
    main()
