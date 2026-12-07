"""Fault-tolerance tests on the small Vision Transformers of vit.py (report/vit_plan.md).

    python vit_eval.py            # needs results/vit_{plain,moe,bank}_s0/ckpt.pt, writes results/vit_eval.json
    python vit_eval.py --parts X  # extra, not in the plan: stronger expert faults, writes results/vit_eval_harsher.json
    python vit_eval.py --seed 1 --parts ABXC   # other seeds (report/tmlr_plan.md, section 7): parts A, B and C go to
                                               # results/vit_eval_s1.json, part X to results/vit_eval_harsher_s1.json
    python vit_eval.py --seed 0 --parts C      # part C alone for seed 0, written to results/vit_eval_s0.json
The seed 0 files vit_eval.json and vit_eval_harsher.json are never overwritten unless --force is given.

Part A, inside the layer. One expert of the mixture-of-experts ViT is corrupted persistently and
silently (its weights become p + |p| * N(0,1)), either in one block or under the same index in every
block. The test images pass as a stream; four ways of routing are compared:
    none        normal routing
    magnitude   per block, a running mean of every expert's output norm; an expert whose mean is an
                outlier among the 8 is masked and its tokens go to the next-best expert
    agreement   the same with the running mean cosine between the two experts chosen for a token
    oracle      the faulty expert is known and masked from the start
The plain ViT gets the same fault on one eighth of its feed-forward hidden units as a reference.

Part B, around the model. Eight independent small ViTs: per-image rules (mean confidence against
hard vote) with 1 to 3 faulty members per image, and the label-free reputation table with members
persistently faulty (logic of reputation.py, all fault sets and methods run side by side).

Part C, around the model, input faults (added for report/tmlr_plan.md, section 7). The same eight
small ViTs with two more fault types: a member whose input is zeroed, and a member whose input is
replaced by N(0, 1) noise (its own noise, in normalised space). Per-image rules as in Part B, and the
reputation table with every choice of 1, 2 or 3 faulty members and the settings of robust_eval.py
(reputation_fast.run_fast). Output saturation and weight perturbation are run through the same
procedure, so the four fault types can be compared in one table.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import signals as S
from data import NUM_CLASSES, load_cifar100, normalize
from faults import perturbed_copy, saturated_probs
from reputation_fast import all_sets, persistent_state, run_fast
from toy_table import predict_gap
from vit import N_EXP, build, corrupt_expert, corrupt_hidden_units, corrupt_random_share, macs

DEV = "cuda"
STREAM_BATCH = 250      # images per step of the stream in Part A
MIN_TOKENS = 200        # routed tokens an expert must have handled before it is judged
Z_CUT = 3.5             # modified z-score (0.6745 * deviation / median absolute deviation) of an outlier
NORM_FACTOR = 1.25      # magnitude table: the mean norm must also differ from the block median by this factor
COS_DROP = 0.05         # agreement table: the mean cosine must also be this far below the block median
ETA, THETA, REP_BATCH = 0.03, 0.5, 25      # reputation table, as in reputation.py
METHODS = [("none", "mean"), ("none", "vote"), ("table", "mean"), ("table", "vote"), ("oracle", "mean")]
NUM_MEMBERS = 8


def load_model(tag: str, variant: str, seed: int = 0):
    run = Path("results") / f"{tag}_{variant}_s{seed}"
    ck = torch.load(run / "ckpt.pt", map_location=DEV, weights_only=True)
    model = build(variant).to(DEV)
    model.load_state_dict(ck["model"])
    return model.eval(), run


@torch.no_grad()
def logits_of(model, x_u8, batch=1000) -> torch.Tensor:
    """(N, M, C) logits of all members."""
    model.eval()
    out = []
    for i in range(0, len(x_u8), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, _ = model(normalize(x_u8[i:i + batch]))
        out.append(z.float())
    return torch.nan_to_num(torch.cat(out))


def acc_of(model, x_u8, y) -> float:
    return (logits_of(model, x_u8)[:, 0].argmax(-1) == y).float().mean().item()


def nanmean(values) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else float("nan")


def average(rows: list[dict]) -> dict:
    return {k: nanmean([r[k] for r in rows]) for k in rows[0]}


# ---------------------------------------------------------------- Part A: inside the layer

def robust_dev(x: torch.Tensor, ok: torch.Tensor):
    """Per block (row): every expert's deviation from the median of the experts marked ok, and the
    same as a modified z-score (0.6745 * deviation / median absolute deviation)."""
    ref = torch.where(ok, x, torch.full_like(x, float("nan")))
    med = ref.nanquantile(0.5, dim=1, keepdim=True)
    mad = (ref - med).abs().nanquantile(0.5, dim=1, keepdim=True)
    dev = x - med
    return dev, 0.6745 * dev / mad.clamp_min(1e-6)


def table_flags(kind: str, norm_sum, count, cos_sum, masks) -> torch.Tensor:
    """(blocks, experts) bool: experts the table newly distrusts. No labels are used."""
    ok = (count >= MIN_TOKENS) & ~masks
    enough = ok.sum(1, keepdim=True) >= 4
    if kind == "magnitude":
        dev, z = robust_dev((norm_sum / count.clamp_min(1)).clamp_min(1e-12).log(), ok)
        return ok & enough & (z.abs() > Z_CUT) & (dev.abs() > math.log(NORM_FACTOR))
    dev, z = robust_dev(cos_sum / count.clamp_min(1), ok)
    return ok & enough & (z < -Z_CUT) & (dev < -COS_DROP)


@torch.no_grad()
def moe_stream(model, x_u8, y, order, mode: str, oracle=None, keep_cos: bool = False) -> dict:
    """One pass over the images in the given order. mode: none | magnitude | agreement | oracle.

    The table modes update per-block running statistics after every batch and mask the experts they
    distrust from the next batch on; a masked expert stays masked. 'none' only records the statistics.
    """
    depth = model.depth
    masks = oracle.clone() if mode == "oracle" else torch.zeros(depth, N_EXP, dtype=torch.bool, device=DEV)
    norm_sum, count, cos_sum = (torch.zeros(depth, N_EXP, device=DEV) for _ in range(3))
    flagged_at = torch.full((depth, N_EXP), -1, device=DEV)
    collect = mode != "oracle"
    hits, cos_all = 0, [[] for _ in range(depth)]
    for bi, i in enumerate(range(0, len(order), STREAM_BATCH)):
        idx = order[i:i + STREAM_BATCH]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, aux = model(normalize(x_u8[idx]), masks=masks, collect=collect)
        hits += (torch.nan_to_num(logits[:, 0].float()).argmax(-1) == y[idx]).sum().item()
        if collect:
            norm_sum += torch.stack([a["norm_sum"] for a in aux]).float()
            count += torch.stack([a["count"] for a in aux]).float()
            cos_sum += torch.stack([a["cos_sum"] for a in aux]).float()
            if keep_cos:
                for b, a in enumerate(aux):
                    cos_all[b].append(a["cos"].float())
            if mode in ("magnitude", "agreement"):
                new = table_flags(mode, norm_sum, count, cos_sum, masks)
                flagged_at[new] = bi
                masks |= new
    nan = torch.full_like(count, float("nan"))
    return {"acc": hits / len(order), "masks": masks, "flagged_at": flagged_at, "count": count,
            "norm": torch.where(count > 0, norm_sum / count.clamp_min(1), nan),
            "cos": torch.where(count > 0, cos_sum / count.clamp_min(1), nan),
            "cos_all": [torch.cat(c) for c in cos_all] if keep_cos else None}


def fault_config(model, x, y, order, blocks: list[int], expert: int, seed: int, sigma: float = 1.0) -> dict:
    """All four ways of routing for one fault, plus how the faulty expert looks in the statistics."""
    bad = corrupt_expert(model, blocks, expert, seed, sigma=sigma)
    truth = torch.zeros(model.depth, N_EXP, dtype=torch.bool, device=DEV)
    truth[blocks, expert] = True
    watch = moe_stream(bad, x, y, order, "none")
    row = {"none": watch["acc"], "oracle": moe_stream(bad, x, y, order, "oracle", oracle=truth)["acc"]}
    for kind in ("magnitude", "agreement"):
        r = moe_stream(bad, x, y, order, kind)
        hit = r["masks"] & truth
        row[kind] = r["acc"]
        row[kind + "_caught"] = hit.sum().item() / truth.sum().item()
        row[kind + "_false"] = float((r["masks"] & ~truth).sum().item())
        row[kind + "_delay"] = r["flagged_at"][hit].float().mean().item() if hit.any() else float("nan")
    seen = watch["count"] >= MIN_TOKENS
    healthy = seen & ~truth
    nan = torch.full_like(watch["norm"], float("nan"))
    med_norm = torch.where(healthy, watch["norm"], nan).nanquantile(0.5, dim=1, keepdim=True)
    med_cos = torch.where(healthy, watch["cos"], nan).nanquantile(0.5, dim=1, keepdim=True)
    dev_norm, z_norm = robust_dev(watch["norm"].clamp_min(1e-12).log(), seen)
    dev_cos, z_cos = robust_dev(watch["cos"], seen)
    share = watch["count"] / (watch["count"].sum(1, keepdim=True) / 2).clamp_min(1)
    pick = lambda t: nanmean(t[truth].float().tolist())
    # threshold-free check: is the faulty expert the most deviant one of its block?
    most_norm = dev_norm.abs().masked_fill(~seen, -1.0).argmax(1)
    least_cos = dev_cos.masked_fill(~seen, 9.0).argmin(1)
    row.update(faulty_norm_ratio=pick(watch["norm"] / med_norm), faulty_cos=pick(watch["cos"]),
               healthy_cos=pick(med_cos.expand_as(truth)), z_norm=pick(z_norm), z_cos=pick(z_cos),
               faulty_token_share=pick(share), judged=(seen & truth).sum().item() / truth.sum().item(),
               norm_most_deviant=(most_norm[blocks] == expert).float().mean().item(),
               cos_lowest=(least_cos[blocks] == expert).float().mean().item())
    return row


def part_a(tag: str, data, limit: int, seed: int = 0) -> dict:
    moe, _ = load_model(tag, "moe", seed)
    plain, _ = load_model(tag, "plain", seed)
    x, y = data["test"]
    if limit:
        x, y = x[:limit], y[:limit]
    n, depth = len(y), moe.depth
    order = torch.randperm(n, device=DEV, generator=torch.Generator(device=DEV).manual_seed(5))
    out = {"n_images": n, "rule": {"stream_batch": STREAM_BATCH, "min_tokens": MIN_TOKENS, "z_cut": Z_CUT,
                                   "norm_factor": NORM_FACTOR, "cos_drop": COS_DROP}}

    # clean model: accuracy, what the tables do without any fault, and how the healthy experts look
    t0 = time.time()
    watch = moe_stream(moe, x, y, order, "none", keep_cos=True)
    clean = {"acc": watch["acc"]}
    for kind in ("magnitude", "agreement"):
        r = moe_stream(moe, x, y, order, kind)
        clean[kind] = r["acc"]
        clean[kind + "_false"] = float(r["masks"].sum().item())
    out["clean"] = clean
    per_pass = (time.time() - t0) / 3
    cos = []
    for c in watch["cos_all"]:
        q = torch.quantile(c[torch.randperm(len(c), device=DEV)[:1_000_000]], torch.tensor([0.1, 0.5, 0.9], device=DEV))
        cos.append({"mean": c.mean().item(), "q10": q[0].item(), "q50": q[1].item(), "q90": q[2].item(),
                    "share_above_0.5": (c > 0.5).float().mean().item(), "share_below_0": (c < 0).float().mean().item(),
                    "hist_20_bins_from_-1_to_1": torch.histc(c, bins=20, min=-1, max=1).div(len(c)).tolist()})
    load = watch["count"] / (watch["count"].sum(1, keepdim=True) / 2)
    out["healthy"] = {"cos_selected_pair_by_block": cos,
                      "cos_selected_pair_all_blocks": torch.cat(watch["cos_all"]).mean().item(),
                      "cos_mean_by_block_and_expert": watch["cos"].tolist(),
                      "norm_mean_by_block_and_expert": watch["norm"].tolist(),
                      "norm_max_over_min_by_block": (watch["norm"].nan_to_num(1e9).amax(1) / watch["norm"].nan_to_num(1e9).amin(1)).tolist(),
                      "token_share_by_block_and_expert": load.tolist()}
    print(f"[A] clean moe {clean}  ({per_pass:.1f}s per pass)", flush=True)
    print("[A] healthy cosine of the two chosen experts, by block:",
          [(round(c["mean"], 3), round(c["q10"], 3), round(c["q90"], 3)) for c in cos], flush=True)
    print("[A] healthy mean norm, max/min by block:", [round(v, 2) for v in out["healthy"]["norm_max_over_min_by_block"]], flush=True)

    # (i) one expert in one block, (ii) the same expert index in every block
    rows_one, by_block = [], []
    for b in range(depth):
        rows = [fault_config(moe, x, y, order, [b], e, seed=1000 + 10 * b + e) for e in range(N_EXP)]
        by_block.append(average(rows))
        rows_one += rows
        print(f"[A] one block, block {b}: " + "  ".join(f"{k} {100 * by_block[-1][k]:.1f}" for k in ("none", "magnitude", "agreement", "oracle"))
              + f"  caught mag {by_block[-1]['magnitude_caught']:.2f} agr {by_block[-1]['agreement_caught']:.2f}", flush=True)
    rows_every = [fault_config(moe, x, y, order, list(range(depth)), e, seed=1500 + e) for e in range(N_EXP)]
    out["one_block"] = {"mean": average(rows_one), "by_block": by_block, "configs": rows_one,
                        "worst_none": min(r["none"] for r in rows_one)}
    out["every_block"] = {"mean": average(rows_every), "configs": rows_every, "worst_none": min(r["none"] for r in rows_every)}
    for name in ("one_block", "every_block"):
        m = out[name]["mean"]
        print(f"[A] {name}: " + "  ".join(f"{k} {100 * m[k]:.1f}" for k in ("none", "magnitude", "agreement", "oracle"))
              + f"  caught mag {m['magnitude_caught']:.2f} (false {m['magnitude_false']:.2f}) agr {m['agreement_caught']:.2f} (false {m['agreement_false']:.2f})"
              + f"  faulty norm x{m['faulty_norm_ratio']:.2f} (most deviant {m['norm_most_deviant']:.2f})"
              + f"  cos faulty {m['faulty_cos']:.3f} healthy {m['healthy_cos']:.3f} (lowest {m['cos_lowest']:.2f})", flush=True)

    # plain ViT: the same fault on one eighth of the feed-forward hidden units
    ref = {"clean": acc_of(plain, x, y), "one_block": {}, "every_block": {}}
    one = {"fault": [], "zeroed": []}
    for b in range(depth):
        for s in range(N_EXP):
            one["fault"].append(acc_of(corrupt_hidden_units(plain, [b], 1 / N_EXP, seed=2000 + 10 * b + s), x, y))
            one["zeroed"].append(acc_of(corrupt_hidden_units(plain, [b], 1 / N_EXP, seed=2000 + 10 * b + s, zero=True), x, y))
    every = {"fault": [], "zeroed": []}
    for s in range(N_EXP):
        every["fault"].append(acc_of(corrupt_hidden_units(plain, list(range(depth)), 1 / N_EXP, seed=2500 + s), x, y))
        every["zeroed"].append(acc_of(corrupt_hidden_units(plain, list(range(depth)), 1 / N_EXP, seed=2500 + s, zero=True), x, y))
    for name, d in (("one_block", one), ("every_block", every)):
        ref[name] = {"fault": nanmean(d["fault"]), "zeroed": nanmean(d["zeroed"]), "fault_worst": min(d["fault"])}
    ref["one_block"]["fault_by_block"] = [nanmean(one["fault"][b * N_EXP:(b + 1) * N_EXP]) for b in range(depth)]
    out["plain_reference"] = ref
    print(f"[A] plain ViT {100 * ref['clean']:.1f} | 1/8 of hidden units, one block: fault {100 * ref['one_block']['fault']:.1f} zeroed {100 * ref['one_block']['zeroed']:.1f}"
          f" | every block: fault {100 * ref['every_block']['fault']:.1f} zeroed {100 * ref['every_block']['zeroed']:.1f}", flush=True)
    return out


def part_a_harsher(tag: str, data, limit: int, seed: int = 0, partial_path: Path | None = None) -> dict:
    """The same faults with a larger noise scale sigma, to see what the tables do once the fault is
    strong enough to do real damage. For seed 0 this was NOT in the plan (added after the planned
    results were seen); for seeds 1 and 2 it is registered in report/tmlr_plan.md, section 7."""
    moe, _ = load_model(tag, "moe", seed)
    plain, _ = load_model(tag, "plain", seed)
    x, y = data["test"]
    if limit:
        x, y = x[:limit], y[:limit]
    depth = moe.depth
    order = torch.randperm(len(y), device=DEV, generator=torch.Generator(device=DEV).manual_seed(5))
    out = {}
    for sigma in (3.0, 10.0):
        every = [fault_config(moe, x, y, order, list(range(depth)), e, seed=1500 + e, sigma=sigma) for e in range(N_EXP)]
        one = [fault_config(moe, x, y, order, [b], e, seed=1000 + 10 * b + e, sigma=sigma) for b in range(depth) for e in (0, 4)]
        ref_every = [acc_of(corrupt_hidden_units(plain, list(range(depth)), 1 / N_EXP, seed=2500 + s, sigma=sigma), x, y) for s in range(N_EXP)]
        ref_one = [acc_of(corrupt_hidden_units(plain, [b], 1 / N_EXP, seed=2000 + 10 * b + s, sigma=sigma), x, y) for b in range(depth) for s in (0, 4)]
        out[f"sigma_{sigma:g}"] = {"every_block": average(every), "every_block_configs": every, "one_block_2_experts_per_block": average(one),
                                   "one_block_configs": one, "plain_every_block": nanmean(ref_every), "plain_every_block_worst": min(ref_every),
                                   "plain_one_block": nanmean(ref_one), "plain_one_block_worst": min(ref_one)}
        for name, m in (("every block", average(every)), ("one block", average(one))):
            print(f"[A+] sigma {sigma:g}, {name}: " + "  ".join(f"{k} {100 * m[k]:.1f}" for k in ("none", "magnitude", "agreement", "oracle"))
                  + f"  caught mag {m['magnitude_caught']:.2f} (false {m['magnitude_false']:.2f}) agr {m['agreement_caught']:.2f} (false {m['agreement_false']:.2f})"
                  + f"  faulty norm x{m['faulty_norm_ratio']:.2f}  cos faulty {m['faulty_cos']:.3f} healthy {m['healthy_cos']:.3f}", flush=True)
        print(f"[A+] sigma {sigma:g}, plain ViT with 1/8 of hidden units: every block {100 * nanmean(ref_every):.1f}  one block {100 * nanmean(ref_one):.1f}", flush=True)
        if partial_path is not None:
            partial_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# ---------------------------------------------------------------- Part B: around the model

def cache_bank(bank, run: Path, data, limit: int) -> dict:
    """Logits of the 8 members, (N, 8, C): clean and with every member's weights perturbed (F4)."""
    bad = perturbed_copy(bank, sigma=1.0, seed=1234)
    stores = {}
    for split in ("val", "test"):
        x, y = data[split]
        if limit:
            x, y = x[:limit], y[:limit]
        raw = {"clean": logits_of(bank, x).half(), "f4_weight": logits_of(bad, x).half(), "y": y}
        if not limit:
            torch.save({k: v.cpu() for k, v in raw.items()}, run / f"logits_{split}.pt")
        stores[split] = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in raw.items()}
    return stores


def choose_faulty(n: int, d: int, m: int, gen) -> torch.Tensor:
    """(N, d) bool with exactly m faulty members per image, chosen uniformly."""
    order = torch.rand(n, d, device=DEV, generator=gen).argsort(1)
    return torch.zeros(n, d, dtype=torch.bool, device=DEV).scatter_(1, order[:, :m], True)


def per_image_rules(store: dict, temps: torch.Tensor) -> dict:
    """S1D1 (stop on mean confidence, decide by the mean) against S2D2 (stop on votes, decide by plurality),
    measured exactly as evaluate.py does: accuracy at 3.5 to 5 members asked on average."""
    y, n = store["y"], len(store["y"])
    to_p = lambda z: (z / temps.view(1, -1, 1)).softmax(-1)
    clean = to_p(store["clean"])
    gen = torch.Generator(device=DEV).manual_seed(23)
    fault_p = {"f3_sat": saturated_probs(n, NUM_MEMBERS, NUM_CLASSES, gen, DEV), "f4_weight": to_p(store["f4_weight"])}
    orders = S.make_orders(n, 5, NUM_MEMBERS, torch.Generator(device=DEV).manual_seed(2026), DEV)
    conds = [("clean", clean)]
    for fam, pf in fault_p.items():
        for m in (1, 2, 3):
            conds.append((f"{fam}_m{m}", torch.where(choose_faulty(n, NUM_MEMBERS, m, gen)[..., None], pf, clean)))
    thr_conf = torch.cat([torch.linspace(0, 1, 101, device=DEV), torch.tensor([float("inf")], device=DEV)])
    thr_votes = torch.arange(1, NUM_MEMBERS + 2, device=DEV, dtype=torch.float32)
    out = {}
    for name, probs in conds:
        st = S.prefix_stats(probs, y, orders)
        m1 = S.stop_matrices(st["conf"], st["ok_mean"], thr_conf)
        m2 = S.stop_matrices(st["votes"], st["ok_vote"], thr_votes)
        out[name] = {"S1D1": S.acc_at(*S.curve(*m1)).mean().item(), "S2D2": S.acc_at(*S.curve(*m2)).mean().item(),
                     "gap_S2D2_minus_S1D1": S.bootstrap_gap(m2, m1),
                     "ask3_mean": st["ok_mean"][..., 0].float().mean().item(), "ask3_vote": st["ok_vote"][..., 0].float().mean().item(),
                     "ask8_mean": st["ok_mean"][..., -1].float().mean().item(), "ask8_vote": st["ok_vote"][..., -1].float().mean().item()}
        del st, m1, m2
    return out


def reputation_streams(p_sets: torch.Tensor, y: torch.Tensor, faulty_sets: torch.Tensor, seed: int) -> dict:
    """reputation.run_stream for all fault sets, both ask sizes and all five methods at once.

    p_sets (S, N, D, C) member probabilities per fault set, faulty_sets (S, D) bool. Every member has
    one number: a running average of how often its answer matched the plurality of the members asked.
    Members below half the median are no longer asked. No labels are used.
    """
    n_sets, n, d, c = p_sets.shape
    combos = [(k, mode, decide) for k in (d, 3) for mode, decide in METHODS]
    g = n_sets * len(combos)
    set_of = torch.arange(n_sets, device=DEV).repeat_interleave(len(combos))
    per_combo = lambda vals, dtype: torch.tensor(vals, device=DEV, dtype=dtype).repeat(n_sets)
    kk = per_combo([k for k, _, _ in combos], torch.long)
    is_table = per_combo([mode == "table" for _, mode, _ in combos], torch.bool)
    is_oracle = per_combo([mode == "oracle" for _, mode, _ in combos], torch.bool)
    by_vote = per_combo([decide == "vote" for _, _, decide in combos], torch.bool)
    faulty = faulty_sets[set_of]
    gen = torch.Generator(device=DEV).manual_seed(seed)
    order = torch.rand(n_sets, n, device=DEV, generator=gen).argsort(1)[set_of]     # one image order per fault set
    rep = torch.ones(g, d, device=DEV)
    hits, asked = torch.zeros(g, device=DEV), torch.zeros(g, device=DEV)
    for i in range(0, n, REP_BATCH):
        idx = order[:, i:i + REP_BATCH]
        b = idx.shape[1]
        pb, yb = p_sets[set_of[:, None], idx], y[idx]
        trusted = torch.where(is_table[:, None], rep >= THETA * rep.median(dim=1, keepdim=True).values, ~(faulty & is_oracle[:, None]))
        score = torch.rand(g, b, d, device=DEV, generator=gen).masked_fill(~trusted[:, None, :], -1.0)
        few = score.argsort(-1, descending=True).argsort(-1) < kk[:, None, None]
        awake = torch.where((kk >= d)[:, None, None], trusted[:, None, :].expand(g, b, d), few)
        w = awake.float()
        mean = (w[..., None] * pb).sum(2) / w.sum(2, keepdim=True)
        arg = pb.argmax(-1)
        votes = (F.one_hot(arg, c) * awake[..., None]).sum(2)
        pred = torch.where(by_vote[:, None], (votes.float() + 0.999 * mean).argmax(-1), mean.argmax(-1))
        hits += (pred == yb).float().sum(1)
        asked += w.sum((1, 2))
        top_votes, plur = votes.max(-1)
        valid = (top_votes >= 2)[..., None] & awake                 # only when a real plurality exists
        seen = valid.float().sum(1)
        rate = ((arg == plur[..., None]) & valid).float().sum(1) / seen.clamp_min(1)
        a = 1 - (1 - ETA) ** seen
        rep = torch.where(is_table[:, None], (1 - a) * rep + a * rate, rep)
    caught = (rep < THETA * rep.median(dim=1, keepdim=True).values) & is_table[:, None]
    out = {}
    for j, (k, mode, decide) in enumerate(combos):
        sl = slice(j, None, len(combos))
        out[f"k{k}_{mode}_{decide}"] = {"acc": (hits[sl] / n).mean().item(), "asked": (asked[sl] / n).mean().item(),
                                        "caught_faulty": (caught[sl] & faulty[sl]).float().sum(1).mean().item(),
                                        "caught_honest": (caught[sl] & ~faulty[sl]).float().sum(1).mean().item()}
    return out


def reputation(store: dict) -> dict:
    y, n = store["y"], len(store["y"])
    clean = store["clean"].softmax(-1)
    gen = torch.Generator(device=DEV).manual_seed(3)
    fault_p = {"f3_sat": saturated_probs(n, NUM_MEMBERS, NUM_CLASSES, gen, DEV), "f4_weight": store["f4_weight"].softmax(-1)}
    pick = torch.Generator().manual_seed(11)
    out = {}
    for name, fam, m in [("clean", None, 0)] + [(f"{fam}_x{m}", fam, m) for fam in fault_p for m in (1, 2, 3)]:
        sets = torch.zeros(NUM_MEMBERS, NUM_MEMBERS, dtype=torch.bool)
        for s in range(NUM_MEMBERS):                 # 8 fault sets: every member once for m = 1, random sets otherwise
            if m == 1:
                sets[s, s] = True
            elif m > 1:
                sets[s, torch.randperm(NUM_MEMBERS, generator=pick)[:m]] = True
        sets = sets.to(DEV)
        if m == 0:
            p_sets = clean[None].expand(NUM_MEMBERS, -1, -1, -1)
        else:
            p_sets = torch.where(sets[:, None, :, None], fault_p[fam][None], clean[None])
        out[name] = reputation_streams(p_sets, y, sets, seed=100)
        r = out[name]
        f = lambda key: f"{100 * r[key]['acc']:5.1f}"
        print(f"[B] {name:14s} ask 3: mean {f('k3_none_mean')} vote {f('k3_none_vote')} table+mean {f('k3_table_mean')} table+vote {f('k3_table_vote')} oracle {f('k3_oracle_mean')}"
              f" caught {r['k3_table_mean']['caught_faulty']:.1f}/{m} false {r['k3_table_mean']['caught_honest']:.1f}"
              f" | ask 8: mean {f('k8_none_mean')} vote {f('k8_none_vote')} table+mean {f('k8_table_mean')} table+vote {f('k8_table_vote')} oracle {f('k8_oracle_mean')}"
              f" caught {r['k8_table_mean']['caught_faulty']:.1f}/{m} false {r['k8_table_mean']['caught_honest']:.1f}", flush=True)
        del p_sets
    return out


def part_b(tag: str, data, limit: int, seed: int = 0) -> dict:
    bank, run = load_model(tag, "bank", seed)
    plain, _ = load_model(tag, "plain", seed)
    stores = cache_bank(bank, run, data, limit)
    test, val = stores["test"], stores["val"]
    y = test["y"]
    x_test = data["test"][0][:len(y)]
    p = test["clean"].softmax(-1)
    pf = test["f4_weight"].softmax(-1)
    members = (p.argmax(-1) == y[:, None]).float().mean(0)
    out = {"n_images": len(y),
           "members": {"acc_each": members.tolist(), "acc_single_mean": members.mean().item(),
                       "acc_all8_mean": (p.mean(1).argmax(-1) == y).float().mean().item(),
                       "conf_honest": p.max(-1).values.mean().item(),
                       "f4_acc": (pf.argmax(-1) == y[:, None]).float().mean().item(), "f4_conf": pf.max(-1).values.mean().item(),
                       "plain_acc": acc_of(plain, x_test, y)}}
    print(f"[B] members {[round(100 * v, 1) for v in members.tolist()]}  all 8 {100 * out['members']['acc_all8_mean']:.1f}"
          f"  plain {100 * out['members']['plain_acc']:.1f}  honest conf {out['members']['conf_honest']:.3f}"
          f"  F4 member acc {100 * out['members']['f4_acc']:.1f} conf {out['members']['f4_conf']:.3f}", flush=True)

    temps = {"raw": torch.ones(NUM_MEMBERS, device=DEV), "temp": S.fit_temperatures(val["clean"], val["y"])}
    out["rules"] = {}
    for calib, t in temps.items():
        out["rules"][calib] = per_image_rules(test, t)
        out["rules"][calib]["temperatures"] = [round(v, 3) for v in t.tolist()]
        for name, r in out["rules"][calib].items():
            if name != "temperatures":
                gap = r["gap_S2D2_minus_S1D1"]
                print(f"[B] rules {calib:4s} {name:14s} S1D1 {100 * r['S1D1']:5.1f}  S2D2 {100 * r['S2D2']:5.1f}"
                      f"  vote - mean {gap['gap_pp']:+5.1f} [{gap['lo_pp']:+5.1f}, {gap['hi_pp']:+5.1f}]", flush=True)

    out["reputation"] = reputation(test)

    shares = {}
    for share in (1 / 32, 1 / 16, 1 / 8, 2 / 8, 3 / 8):
        accs = [acc_of(corrupt_random_share(plain, share, seed=3000 + s), x_test, y) for s in range(5)]
        shares[f"{share:.5f}"] = {"mean": sum(accs) / len(accs), "min": min(accs), "max": max(accs)}
    out["plain_random_share_of_all_weights"] = shares
    print("[B] plain ViT, random share of all weights corrupted:", {k: round(100 * v["mean"], 1) for k, v in shares.items()}, flush=True)
    return out


# ---------------------------------------------------------------- Part C: input faults around the model

FAMILIES_C = ("f1_zero", "f2_noise", "f3_sat", "f4_weight")


@torch.no_grad()
def logits_from(model, x_fn, n: int, batch: int = 1000) -> torch.Tensor:
    """x_fn(start, stop) -> normalised inputs, (B,3,32,32) or (M,B,3,32,32). Returns (N, M, C) logits."""
    model.eval()
    out = []
    for i in range(0, n, batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, _ = model(x_fn(i, min(i + batch, n)))
        out.append(z.float())
    return torch.nan_to_num(torch.cat(out))


def cache_inputs(bank, run: Path, data, limit: int, seed: int = 1234) -> dict:
    """Member logits (N, 8, C) per split with EVERY member in the given state: clean and f4_weight
    (taken from Part B's files when they exist), f1_zero (all-zero normalised input) and f2_noise
    (N(0, 1) input, a separate draw for every member and image)."""
    stores = {}
    for si, split in enumerate(("val", "test")):
        x, y = data[split]
        if limit:
            x, y = x[:limit], y[:limit]
        n = len(y)
        base_file = run / f"logits_{split}.pt"
        if base_file.exists() and not limit:
            base = torch.load(base_file, map_location=DEV, weights_only=True)
            raw = {"clean": base["clean"], "f4_weight": base["f4_weight"]}
        else:
            bad = perturbed_copy(bank, sigma=1.0, seed=1234)
            raw = {"clean": logits_of(bank, x).half(), "f4_weight": logits_of(bad, x).half()}
        gen = torch.Generator(device=DEV).manual_seed(seed + si)
        raw["f1_zero"] = logits_from(bank, lambda a, b: torch.zeros(b - a, 3, 32, 32, device=DEV), n).half()
        raw["f2_noise"] = logits_from(
            bank, lambda a, b: torch.randn(NUM_MEMBERS, b - a, 3, 32, 32, device=DEV, generator=gen), n).half()
        if not limit:
            torch.save({k: raw[k].cpu() for k in ("f1_zero", "f2_noise")}, run / f"logits_inputs_{split}.pt")
        stores[split] = {k: v.float() for k, v in raw.items()}
        stores[split]["y"] = y
    return stores


def member_stats(probs: torch.Tensor, y: torch.Tensor) -> dict:
    """Accuracy, mean max-probability and pairwise same-class rate when every member is in this state."""
    pmax, arg = probs.max(-1)
    d = probs.shape[1]
    same = [(arg[:, a] == arg[:, b]).float().mean().item() for a in range(d) for b in range(a + 1, d)]
    return {"acc": (arg == y[:, None]).float().mean().item(), "conf": pmax.mean().item(),
            "same_class_rate": sum(same) / len(same)}


def rules_c(stores: dict, temps: torch.Tensor) -> dict:
    """Per-image rules for the four fault types with 1 to 3 faulty members per image (test split), how the
    faulty members look, and the fixed-table prediction (toy_table.predict_gap) read from the validation split."""
    to_p = lambda z: (z / temps.view(1, -1, 1)).softmax(-1)
    gen = torch.Generator(device=DEV).manual_seed(29)
    probs, stats = {}, {}
    for split in ("val", "test"):
        st = stores[split]
        probs[split] = {"clean": to_p(st["clean"]), "f1_zero": to_p(st["f1_zero"]), "f2_noise": to_p(st["f2_noise"]),
                        # F3 saturates the member's final output, so calibration does not soften it
                        "f3_sat": saturated_probs(len(st["y"]), NUM_MEMBERS, NUM_CLASSES, gen, DEV), "f4_weight": to_p(st["f4_weight"])}
        stats[split] = {name: member_stats(p, st["y"]) for name, p in probs[split].items()}
    y, n = stores["test"]["y"], len(stores["test"]["y"])
    clean = probs["test"]["clean"]
    orders = S.make_orders(n, 5, NUM_MEMBERS, torch.Generator(device=DEV).manual_seed(2026), DEV)
    thr_conf = torch.cat([torch.linspace(0, 1, 101, device=DEV), torch.tensor([float("inf")], device=DEV)])
    thr_votes = torch.arange(1, NUM_MEMBERS + 2, device=DEV, dtype=torch.float32)
    conds = [("clean", clean, None, 0)]
    for fam in FAMILIES_C:
        for m in (1, 2, 3):
            conds.append((f"{fam}_m{m}", torch.where(choose_faulty(n, NUM_MEMBERS, m, gen)[..., None], probs["test"][fam], clean), fam, m))
    out = {"members": stats, "conditions": {}}
    honest_conf = stats["val"]["clean"]["conf"]
    for name, p, fam, m in conds:
        st = S.prefix_stats(p, y, orders)
        m1 = S.stop_matrices(st["conf"], st["ok_mean"], thr_conf)
        m2 = S.stop_matrices(st["votes"], st["ok_vote"], thr_votes)
        row = {"S1D1": S.acc_at(*S.curve(*m1)).mean().item(), "S2D2": S.acc_at(*S.curve(*m2)).mean().item(),
               "gap_S2D2_minus_S1D1": S.bootstrap_gap(m2, m1),
               "ask3_mean": st["ok_mean"][..., 0].float().mean().item(), "ask3_vote": st["ok_vote"][..., 0].float().mean().item(),
               "ask8_mean": st["ok_mean"][..., -1].float().mean().item(), "ask8_vote": st["ok_vote"][..., -1].float().mean().item()}
        if fam is not None:        # prediction from validation statistics only
            f = stats["val"][fam]
            row["toy_v0_pp"] = predict_gap(honest_conf, f["conf"], m, f["same_class_rate"])
        out["conditions"][name] = row
        del st, m1, m2
    return out


def reputation_all_sets(test: dict, seed: int) -> dict:
    """The label-free reputation table exactly as robust_eval.py runs it for the CNN modules: every choice
    of 1, 2 or 3 persistently faulty members, 3 or all 8 members asked, five methods."""
    y, n = test["y"], len(test["y"])
    clean = test["clean"].softmax(-1)
    gen = torch.Generator(device=DEV).manual_seed(3)
    fault_p = {"f1_zero": test["f1_zero"].softmax(-1), "f2_noise": test["f2_noise"].softmax(-1),
               "f3_sat": saturated_probs(n, NUM_MEMBERS, NUM_CLASSES, gen, DEV), "f4_weight": test["f4_weight"].softmax(-1)}

    def run_all(state, fault, truth):
        r = {}
        for k in (3, NUM_MEMBERS):
            for mode, decide in METHODS:
                acc, asked, rep = run_fast(clean, fault, y, state, mode, decide, k, seed=100 + seed)
                e = {"acc": acc.mean().item(), "asked": asked.mean().item(), "acc_worst_set": acc.min().item()}
                if mode == "table":
                    caught = rep < 0.5 * rep.median(dim=1, keepdim=True).values
                    e["caught_faulty"] = (caught & truth).float().sum(1).mean().item()
                    e["caught_honest"] = (caught & ~truth).float().sum(1).mean().item()
                r[f"k{k}_{mode}_{decide}"] = e
        return r

    none = torch.zeros(1, NUM_MEMBERS, dtype=torch.bool, device=DEV)
    out = {"clean": run_all(persistent_state(none, n), clean, none)}
    for fam, fp in fault_p.items():
        for m in (1, 2, 3):
            sets = all_sets(m, NUM_MEMBERS)                       # every choice of faulty members: 8, 28, 56
            out[f"{fam}_m{m}"] = run_all(persistent_state(sets, n), fp, sets)
    return out


def part_c(tag: str, data, limit: int, seed: int = 0) -> dict:
    bank, run = load_model(tag, "bank", seed)
    stores = cache_inputs(bank, run, data, limit)
    test, val = stores["test"], stores["val"]
    out = {"n_images": len(test["y"]), "rules": {}}
    temps = {"raw": torch.ones(NUM_MEMBERS, device=DEV), "temp": S.fit_temperatures(val["clean"], val["y"])}
    for calib, t in temps.items():
        r = rules_c(stores, t)
        r["temperatures"] = [round(v, 3) for v in t.tolist()]
        out["rules"][calib] = r
        ms = r["members"]["test"]
        print(f"[C] {calib}: honest conf {ms['clean']['conf']:.3f} | " + " | ".join(
            f"{fam}: acc {100 * ms[fam]['acc']:.1f} conf {ms[fam]['conf']:.3f} same-class {ms[fam]['same_class_rate']:.3f}" for fam in FAMILIES_C), flush=True)
        for name, c in r["conditions"].items():
            gap = c["gap_S2D2_minus_S1D1"]
            toy = f"  table prediction {c['toy_v0_pp']:+5.1f}" if "toy_v0_pp" in c else ""
            print(f"[C] rules {calib:4s} {name:14s} S1D1 {100 * c['S1D1']:5.1f}  S2D2 {100 * c['S2D2']:5.1f}"
                  f"  vote - mean {gap['gap_pp']:+5.1f} [{gap['lo_pp']:+5.1f}, {gap['hi_pp']:+5.1f}]{toy}", flush=True)
    out["reputation_all_sets"] = reputation_all_sets(test, seed)
    f = lambda r, key: f"{100 * r[key]['acc']:5.1f}"
    for name, r in out["reputation_all_sets"].items():
        t3, t8 = r["k3_table_mean"], r["k8_table_mean"]
        print(f"[C] {name:14s} ask 3: mean {f(r, 'k3_none_mean')} vote {f(r, 'k3_none_vote')} table+mean {f(r, 'k3_table_mean')} table+vote {f(r, 'k3_table_vote')} known {f(r, 'k3_oracle_mean')}"
              f" caught {t3['caught_faulty']:.2f} false {t3['caught_honest']:.2f} worst set {100 * t3['acc_worst_set']:.1f}"
              f" | ask 8: mean {f(r, 'k8_none_mean')} vote {f(r, 'k8_none_vote')} table+mean {f(r, 'k8_table_mean')} known {f(r, 'k8_oracle_mean')}"
              f" caught {t8['caught_faulty']:.2f} false {t8['caught_honest']:.2f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="vit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--parts", type=str, default="AB")
    ap.add_argument("--limit", type=int, default=0, help="use only the first images of each split (dry run)")
    ap.add_argument("--force", action="store_true", help="allow overwriting the seed 0 files vit_eval.json and vit_eval_harsher.json")
    args = ap.parse_args()
    torch.manual_seed(0)
    data = load_cifar100(device=DEV)
    res, seed, dry = Path("results"), args.seed, "_dry" if args.limit else ""
    legacy = seed == 0 and not args.limit            # the original seed 0 files keep their names
    path = res / (f"{args.tag}_eval.json" if legacy else f"{args.tag}_eval{dry}_s{seed}.json")                      # parts A, B
    extra_path = res / (f"{args.tag}_eval_harsher.json" if legacy else f"{args.tag}_eval_harsher{dry}_s{seed}.json")  # part X
    c_path = res / f"{args.tag}_eval{dry}_s{seed}.json"                                                               # part C
    if legacy and not args.force:
        if set(args.parts) & set("AB") and path.exists():
            raise SystemExit(f"{path} exists; refusing to overwrite the seed 0 results (use --force)")
        if "X" in args.parts and extra_path.exists():
            raise SystemExit(f"{extra_path} exists; refusing to overwrite the seed 0 results (use --force)")
    load = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    dump = lambda p, obj: p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    out = load(path)
    models = {}
    for v in ("plain", "moe", "bank"):
        run = res / f"{args.tag}_{v}_s{seed}"
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        met = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        models[v] = {"macs_total": cfg["macs_total"], "params": cfg["params"], "epochs": cfg["epochs"], "test": met["test"],
                     "val": met["val"], "seconds_per_epoch": met["seconds_per_epoch"], "train_minutes": round(met["seconds_total"] / 60, 1)}
    out["models"] = models
    print(f"seed {seed} models:", {k: (v["test"], f"{v['macs_total'] / 1e6:.1f}M") for k, v in models.items()}, flush=True)
    t0 = time.time()
    if "A" in args.parts:
        out["part_a"] = part_a(args.tag, data, args.limit, seed)
        dump(path, out)
        print(f"part A done in {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    if "B" in args.parts:
        out["part_b"] = part_b(args.tag, data, args.limit, seed)
        dump(path, out)
        print(f"part B done in {time.time() - t0:.0f}s", flush=True)
    if set(args.parts) & set("AB"):
        print(f"wrote {path}", flush=True)
    t0 = time.time()
    if "X" in args.parts:               # stronger expert faults, kept in their own file
        extra = part_a_harsher(args.tag, data, args.limit, seed, partial_path=extra_path)
        dump(extra_path, extra)
        print(f"harsher faults done in {time.time() - t0:.0f}s, wrote {extra_path}", flush=True)
    t0 = time.time()
    if "C" in args.parts:               # input faults around the model; for seed 0 in its own new file
        out_c = out if c_path == path else load(c_path)
        out_c.setdefault("models", models)
        out_c["part_c"] = part_c(args.tag, data, args.limit, seed)
        dump(c_path, out_c)
        print(f"part C done in {time.time() - t0:.0f}s, wrote {c_path}", flush=True)


if __name__ == "__main__":
    main()
