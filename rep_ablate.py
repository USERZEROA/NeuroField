"""Reputation table: robustness, ablations, intermittent faults, Dawid-Skene (report/tmlr_plan.md, E3, A4, S3, B6).

    python rep_ablate.py --out results/tmlr_rep_weak.json results/pilot_L20_s0 results/pilot_L20_s1 results/pilot_L20_s2

Runs on the CPU (the tensors are small), so it does not need the GPU queue. `run_table` is
reputation_fast.run_fast with switches for every component that the ablation removes or replaces:
    stat       'plurality' (ours) | 'mean_agree' | 'pairwise' | 'conf'
    forget     exponential forgetting (ours) or a cumulative average
    probe      share of images on which a distrusted node is spot-checked
    thresh     'relative' (below theta x median, ours) | 'absolute'
    use        'ask' (untrusted nodes are not asked, ours) | 'decide' (asked at random, only ignored in the decision)
    weight     'hard' exclusion (ours) | 'soft' weighting by reputation
    min_votes  the plurality must have at least this many votes for an image to count (ours: 2)
Faults: f1_zero, f2_noise, f3_sat, f4_weight, f6_perm (confidence-matched wrong answers) and f3c_sat
(all faulty nodes of an image point at the same wrong class).
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import time
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F

DEV = "cpu"


def load(run_dir: Path) -> dict:
    raw = torch.load(run_dir / "logits_test.pt", map_location="cpu", weights_only=True)
    y = raw["y"]
    clean = raw["clean"].float().softmax(-1)
    n, d, c = clean.shape
    g = torch.Generator().manual_seed(909)
    j = torch.randint(0, c, (n, d), generator=g)
    sat = torch.full((n, d, c), 0.01 / (c - 1)).scatter_(2, j[..., None], 0.99)
    jc = j[:, :1].expand(n, d)
    satc = torch.full((n, d, c), 0.01 / (c - 1)).scatter_(2, jc[..., None], 0.99)
    perms = []
    gp = torch.Generator().manual_seed(777)
    for _ in range(d):
        while True:
            p = torch.randperm(c, generator=gp)
            if not (p == torch.arange(c)).any():
                break
        perms.append(p)
    perm = torch.zeros_like(clean).scatter_(2, torch.stack(perms)[None].expand(n, d, c), clean)
    fam = {"f1_zero": raw["f1_zero"].float().softmax(-1), "f2_noise": raw["f2_noise"].float().softmax(-1),
           "f3_sat": sat, "f4_weight": raw["f4_weight"].float().softmax(-1), "f6_perm": perm, "f3c_sat": satc}
    return {"y": y, "clean": clean, "fam": fam}


def all_sets(m: int, d: int = 8) -> torch.Tensor:
    combos = list(combinations(range(d), m))
    sets = torch.zeros(len(combos), d, dtype=torch.bool)
    for i, chosen in enumerate(combos):
        sets[i, list(chosen)] = True
    return sets


def some_sets(m: int, count: int, d: int = 8, seed: int = 0) -> torch.Tensor:
    full = all_sets(m, d)
    if len(full) <= count:
        return full
    return full[torch.randperm(len(full), generator=torch.Generator().manual_seed(seed))[:count]]


def intermittent_state(sets: torch.Tensor, n: int, burst: float, share: float, seed: int) -> torch.Tensor:
    s_n, d = sets.shape
    gen = torch.Generator().manual_seed(seed)
    leave = 1.0 / burst
    enter = min(1.0, leave * share / (1 - share))
    u = torch.rand(n, s_n, d, generator=gen)
    cur = torch.rand(s_n, d, generator=gen) < share
    out = torch.zeros(n, s_n, d, dtype=torch.bool)
    for t in range(n):
        cur = torch.where(cur, u[t] >= leave, u[t] < enter)
        out[t] = cur
    return (out & sets[None]).permute(1, 0, 2).contiguous()


def trusted_from(rep: torch.Tensor, stat: str, thresh: str, theta: float, abs_thresh: float) -> torch.Tensor:
    if stat == "conf":                      # a node is distrusted if its mean max-probability is an outlier
        med = rep.median(dim=1, keepdim=True).values
        mad = (rep - med).abs().median(dim=1, keepdim=True).values.clamp_min(1e-6)
        z = 0.6745 * (rep - med).abs() / mad
        ratio = torch.maximum(rep / med.clamp_min(1e-6), med / rep.clamp_min(1e-6))
        return ~((z > 3.5) & (ratio > 1.25))
    if thresh == "absolute":
        return rep >= abs_thresh
    if thresh == "relative_max":            # post hoc variant (after R2): compare with the best node, not the median
        return rep >= theta * rep.max(dim=1, keepdim=True).values
    return rep >= theta * rep.median(dim=1, keepdim=True).values


@torch.no_grad()
def run_table(clean, fault, y, state, k, *, mode="table", decide="mean", stat="plurality", eta=0.03, theta=0.5, probe=0.1,
              batch=50, forget=True, thresh="relative", abs_thresh=0.2, use="ask", weight="hard", min_votes=2,
              seed=0, order=None) -> dict:
    """clean, fault (N, D, C); state (S, N, D) bool by stream position. Returns per-setting accuracy, cost, final trust."""
    s_n, n, d = state.shape
    c = clean.shape[-1]
    gen = torch.Generator().manual_seed(seed)
    if order is None:
        order = torch.randperm(n, generator=gen)
    rep = torch.ones(s_n, d)
    tot = torch.zeros(s_n, d)
    hits, asked = torch.zeros(s_n), torch.zeros(s_n)
    for i in range(0, n, batch):
        idx = order[i:i + batch]
        b = len(idx)
        st_ = state[:, i:i + b]
        p = torch.where(st_[..., None], fault[idx][None], clean[idx][None])                 # S,b,D,C
        if mode == "table":
            trusted = trusted_from(rep, stat, thresh, theta, abs_thresh)[:, None].expand(s_n, b, d)
        elif mode == "oracle":
            trusted = ~st_
        else:
            trusted = torch.ones(s_n, b, d, dtype=torch.bool)
        pick_from = trusted if (use == "ask" and weight == "hard") or mode != "table" else torch.ones_like(trusted)
        if k >= d:
            awake = pick_from.clone()
        else:
            score = torch.rand(s_n, b, d, generator=gen).masked_fill(~pick_from, -1.0)
            awake = torch.zeros(s_n, b, d, dtype=torch.bool).scatter_(2, score.topk(k, dim=2).indices, True)
            awake = awake & (pick_from | (pick_from.sum(2, keepdim=True) == 0))
        ref = awake & trusted if mode == "table" and weight == "hard" else awake             # nodes whose answers count
        ref = torch.where(ref.sum(2, keepdim=True) > 0, ref, awake)
        w = ref.float()
        if mode == "table" and weight == "soft":
            w = awake.float() * rep[:, None, :].clamp_min(1e-4)
        arg = p.argmax(-1)
        mean = (w[..., None] * p).sum(2) / w.sum(2, keepdim=True).clamp_min(1e-9)
        wvotes = (F.one_hot(arg, c) * w[..., None]).sum(2)
        pred = mean.argmax(-1) if decide == "mean" else (wvotes + 0.999 * mean * w.sum(2, keepdim=True).clamp(max=1.0)).argmax(-1)
        hits += (pred == y[idx][None]).float().sum(1)
        asked += awake.float().sum((1, 2))
        if mode != "table":
            continue
        spot = torch.zeros_like(awake)
        if use == "ask" and weight == "hard" and probe > 0:
            spot = (~trusted) & (torch.rand(s_n, b, d, generator=gen) < probe)
            asked += spot.float().sum((1, 2))
        seen_mask = awake | spot
        votes = (F.one_hot(arg, c) * ref[..., None]).sum(2)                                 # unweighted, reference nodes
        if stat == "plurality":
            top_votes, plur = votes.max(-1)
            seen_mask = seen_mask & (top_votes >= min_votes)[..., None]
            good = (arg == plur[..., None]).float()
        elif stat == "mean_agree":
            good = (arg == (ref.float()[..., None] * p).sum(2).argmax(-1)[..., None]).float()
        elif stat == "pairwise":
            same = votes.gather(2, arg) - ref.float()                                       # other reference nodes with my answer
            others = ref.float().sum(2, keepdim=True) - ref.float()
            seen_mask = seen_mask & (others > 0)
            good = same / others.clamp_min(1)
        elif stat == "conf":
            good = p.max(-1).values
        else:
            raise ValueError(stat)
        seen = seen_mask.float().sum(1)
        rate = (good * seen_mask.float()).sum(1) / seen.clamp_min(1)
        if forget and stat != "conf":
            a = 1 - (1 - eta) ** seen
        elif forget:                                    # a running mean has no optimistic start value: warm up, then forget
            a = torch.maximum(1 - (1 - eta) ** seen, seen / (tot + seen).clamp_min(1))
        else:
            a = seen / (tot + seen).clamp_min(1)
        rep = (1 - a) * rep + a * rate
        tot += seen
    out = {"acc": hits / n, "asked": asked / n}
    if mode == "table":
        out["trusted"] = trusted_from(rep, stat, thresh, theta, abs_thresh)
    return out


def dawid_skene(clean, fault, y, sets, k, seed=0, iters=25) -> torch.Tensor:
    """One-coin Dawid-Skene on hard labels over the whole stream (transductive, no labels). Accuracy per setting."""
    n, d, c = clean.shape
    gen = torch.Generator().manual_seed(seed)
    accs = []
    for s in sets:
        arg = torch.where(s[None, :, None], fault, clean).argmax(-1)                        # (N, D)
        if k >= d:
            asked = torch.ones(n, d, dtype=torch.bool)
        else:
            asked = torch.zeros(n, d, dtype=torch.bool).scatter_(1, torch.rand(n, d, generator=gen).topk(k, dim=1).indices, True)
        a = torch.full((d,), 0.7)
        for _ in range(iters):
            hit, miss = a.clamp(0.02, 0.98).log(), ((1 - a.clamp(0.02, 0.98)) / (c - 1)).log()
            logp = (asked.float() * miss[None]).sum(1, keepdim=True).expand(n, c).clone()
            logp.scatter_add_(1, arg, asked.float() * (hit - miss)[None])
            post = logp.softmax(-1)
            a = (post.gather(1, arg) * asked.float()).sum(0) / asked.float().sum(0).clamp_min(1)
        accs.append((logp.argmax(-1) == y).float().mean())
    return torch.stack(accs)


# ---------------------------------------------------------------- experiment helpers

def refs(data, fam, sets, k, state=None, batch=50, seed=0) -> dict:
    """The comparisons that do not depend on the table's settings."""
    n = len(data["y"])
    state = sets[:, None, :].expand(len(sets), n, sets.shape[1]) if state is None else state
    f = data["fam"][fam]
    out = {}
    for name, mode, dec in (("none_mean", "none", "mean"), ("none_vote", "none", "vote"), ("oracle", "oracle", "mean")):
        out[name] = 100 * run_table(data["clean"], f, data["y"], state, k, mode=mode, decide=dec, batch=batch, seed=seed)["acc"].mean().item()
    return out


def table(data, fam, sets, k, state=None, seed=0, **kw) -> dict:
    n = len(data["y"])
    persistent = state is None
    state = sets[:, None, :].expand(len(sets), n, sets.shape[1]) if persistent else state
    r = run_table(data["clean"], data["fam"][fam], data["y"], state, k, mode="table", seed=seed, **kw)
    out = {"acc": 100 * r["acc"].mean().item(), "asked": r["asked"].mean().item()}
    out["caught_faulty"] = ((~r["trusted"]) & sets).float().sum(1).mean().item()
    out["caught_honest"] = ((~r["trusted"]) & ~sets).float().sum(1).mean().item()
    return out


def run_one(run_dir: Path) -> dict:
    data = load(run_dir)
    n = len(data["y"])
    res = {}
    t0 = time.time()

    # ---- E3 R1: sensitivity of the four settings (3 faulty nodes, 3 asked)
    r1 = {}
    grids = {"eta": (0.003, 0.01, 0.03, 0.1, 0.3), "theta": (0.3, 0.5, 0.7, 0.9), "probe": (0.0, 0.05, 0.1, 0.2, 0.5), "batch": (1, 5, 50, 200)}
    for fam, m in (("clean", 0), ("f3_sat", 3), ("f2_noise", 3), ("f1_zero", 3)):
        sets = all_sets(m) if m else torch.zeros(1, 8, dtype=torch.bool)
        fkey = fam if m else "f3_sat"
        block = {"refs": refs(data, fkey, sets, 3)}
        for name, values in grids.items():
            block[name] = {str(v): table(data, fkey, sets, 3, **{name: v}) for v in values}
        r1[fam] = block
    res["R1"] = r1
    print(f"  R1 done {time.time() - t0:.0f}s", flush=True)

    # ---- E3 R2 / R3: number of faulty nodes, scattered and colluding
    for tag, fam in (("R2", "f3_sat"), ("R3", "f3c_sat")):
        block = {}
        for k in (3, 8):
            for m in range(1, 8):
                sets = all_sets(m)
                block[f"k{k}_m{m}"] = {**refs(data, fam, sets, k), "table_mean": table(data, fam, sets, k),
                                       "table_vote": table(data, fam, sets, k, decide="vote")["acc"]}
        res[tag] = block
    print(f"  R2/R3 done {time.time() - t0:.0f}s", flush=True)

    # ---- E3 R4: banks of 3 and 5 members (subsets of the 8), one or two persistently saturated members
    r4 = {}
    for size, k, m in ((3, 3, 1), (5, 5, 1), (5, 3, 1), (5, 5, 2)):
        rows = []
        for sub in some_sets(size, 16, seed=size):
            cols = sub.nonzero().squeeze(1)
            d2 = {"y": data["y"], "clean": data["clean"][:, cols], "fam": {"f3_sat": data["fam"]["f3_sat"][:, cols]}}
            sets = all_sets(m, size)
            rows.append({**refs(d2, "f3_sat", sets, k), "table_mean": table(d2, "f3_sat", sets, k)})
        r4[f"n{size}_k{k}_m{m}"] = {"none_mean": st.mean(r["none_mean"] for r in rows), "none_vote": st.mean(r["none_vote"] for r in rows),
                                    "oracle": st.mean(r["oracle"] for r in rows), "table": st.mean(r["table_mean"]["acc"] for r in rows),
                                    "caught_faulty": st.mean(r["table_mean"]["caught_faulty"] for r in rows),
                                    "caught_honest": st.mean(r["table_mean"]["caught_honest"] for r in rows)}
    res["R4"] = r4

    # ---- E3 R6: no faults, images arrive sorted by class
    none = torch.zeros(1, 8, dtype=torch.bool)
    order = data["y"].argsort(stable=True)
    st0 = none[:, None, :].expand(1, n, 8)
    r6 = {}
    for name, o in (("shuffled", None), ("sorted", order)):
        r = run_table(data["clean"], data["fam"]["f3_sat"], data["y"], st0, 3, mode="table", order=o)
        base = run_table(data["clean"], data["fam"]["f3_sat"], data["y"], st0, 3, mode="none", order=o)
        r6[name] = {"acc": 100 * r["acc"].item(), "acc_no_table": 100 * base["acc"].item(), "excluded_honest": (~r["trusted"]).float().sum().item()}
    sets3 = all_sets(3)
    st3 = sets3[:, None, :].expand(len(sets3), n, 8)
    r = run_table(data["clean"], data["fam"]["f3_sat"], data["y"], st3, 3, mode="table", order=order)
    r6["sorted_f3_m3"] = {"acc": 100 * r["acc"].mean().item(), "caught_faulty": ((~r["trusted"]) & sets3).float().sum(1).mean().item(),
                          "caught_honest": ((~r["trusted"]) & ~sets3).float().sum(1).mean().item()}
    res["R6"] = r6
    print(f"  R4/R6 done {time.time() - t0:.0f}s", flush=True)

    # ---- A4: ablation of the table's components (3 asked)
    variants = {"ours": {}, "C1_conf_stat": {"stat": "conf"}, "C2_mean_agree": {"stat": "mean_agree"}, "C3_pairwise": {"stat": "pairwise"},
                "C4_no_forgetting": {"forget": False}, "C5_no_spot_checks": {"probe": 0.0}, "C6_absolute_threshold": {"thresh": "absolute"},
                "C7_decision_only": {"use": "decide"}, "C8_soft_weights": {"weight": "soft"}, "C9_no_min_votes": {"min_votes": 1}}
    a4 = {}
    for fam in ("f3_sat", "f2_noise", "f1_zero", "f6_perm", "f4_weight"):
        sets = all_sets(3)
        a4[f"{fam}_m3"] = {"refs": refs(data, fam, sets, 3), **{v: table(data, fam, sets, 3, **kw) for v, kw in variants.items()}}
    a4["clean"] = {"refs": refs(data, "f3_sat", none, 3), **{v: table(data, "f3_sat", none, 3, **kw) for v, kw in variants.items()}}
    for k in (3, 8):                                                     # intermittent: 2 nodes, faulty 30% of the time, bursts of 200
        sets = all_sets(2)
        state = intermittent_state(sets, n, 200, 0.3, seed=5)
        block = {"refs": refs(data, "f3_sat", sets, k, state=state, batch=5)}
        for v, kw in variants.items():
            block[v] = table(data, "f3_sat", sets, k, state=state, batch=5, **kw)
            block[v]["acc_vote"] = table(data, "f3_sat", sets, k, state=state, batch=5, decide="vote", **kw)["acc"]
        a4[f"intermittent_b200_k{k}"] = block
    res["A4"] = a4
    print(f"  A4 done {time.time() - t0:.0f}s", flush=True)

    # ---- S3: intermittent faults, other fault types, shares and node counts (3 asked)
    s3 = {}
    combos = [(m, 0.3) for m in (1, 2, 3)] + [(2, 0.1), (2, 0.5)]
    for fam in ("f3_sat", "f4_weight", "f2_noise", "f1_zero"):
        for m, share in combos:
            sets = some_sets(m, 8, seed=m)
            for burst in (1, 20, 200, 2000):
                state = intermittent_state(sets, n, burst, share, seed=burst + m)
                rf = refs(data, fam, sets, 3, state=state, batch=5)
                tm = table(data, fam, sets, 3, state=state, batch=5)["acc"]
                tv = table(data, fam, sets, 3, state=state, batch=5, decide="vote")["acc"]
                base, best = max(rf["none_mean"], rf["none_vote"]), max(tm, tv)
                s3[f"{fam}_m{m}_share{share}_b{burst}"] = {**rf, "table_mean": tm, "table_vote": tv, "harm": rf["oracle"] - base,
                                                           "recovered_strict": (best - base) / max(rf["oracle"] - base, 1e-9)}
    res["S3"] = s3
    print(f"  S3 done {time.time() - t0:.0f}s", flush=True)

    # ---- B6: Dawid-Skene against the table, persistent faults
    b6 = {}
    for fam, m in (("f3_sat", 1), ("f3_sat", 3), ("f4_weight", 3), ("f2_noise", 3), ("f1_zero", 3), ("f6_perm", 3)):
        sets = all_sets(m)
        for k in (8, 3):
            b6[f"{fam}_m{m}_k{k}"] = {**refs(data, fam, sets, k), "table_mean": table(data, fam, sets, k)["acc"],
                                      "table_vote": table(data, fam, sets, k, decide="vote")["acc"],
                                      "dawid_skene": 100 * dawid_skene(data["clean"], data["fam"][fam], data["y"], sets, k).mean().item()}
    res["B6"] = b6
    print(f"  B6 done {time.time() - t0:.0f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    data = {}
    for r in args.runs:
        print(Path(r).name, flush=True)
        data[Path(r).name] = run_one(Path(r))
        Path(args.out).write_text(json.dumps(data), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
