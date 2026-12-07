"""Reputation table test: can the system notice a node that stays broken, without labels?

    python reputation.py

Earlier experiments treated every image independently, so the centre had nothing to learn about
individual nodes. Here some nodes are PERSISTENTLY faulty for the whole stream of test images.
The system keeps one number per node: a running average of how often that node's answer matched
the plurality of the nodes that were asked. Nodes whose number falls below half the median are
no longer trusted. No labels are used for this.

Frozen 8-module bank of the pilot (results/pilot_L20_s0), raw outputs. Compared, per condition:
    plain mean / plain vote            no table
    table + mean / table + vote        only trusted nodes are asked
    oracle                             the faulty nodes are known and never asked
both when all nodes are asked and when only 3 are asked per image. Writes results/reputation.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from faults import saturated_probs

DEV = "cuda"
ETA, THETA, BATCH = 0.03, 0.5, 25


def run_stream(p, y, faulty, mode, decide, k, seed):
    """One pass over the test images in random order. mode: 'none' | 'table' | 'oracle'."""
    n, d, c = p.shape
    gen = torch.Generator(device=DEV).manual_seed(seed)
    order = torch.randperm(n, device=DEV, generator=gen)
    rep = torch.ones(d, device=DEV)
    hits, asked = 0, 0.0
    for i in range(0, n, BATCH):
        idx = order[i:i + BATCH]
        pb, yb, b = p[idx], y[idx], len(idx)
        if mode == "table":
            trusted = rep >= THETA * rep.median()
        elif mode == "oracle":
            trusted = ~faulty
        else:
            trusted = torch.ones(d, dtype=torch.bool, device=DEV)
        if k >= d:
            awake = trusted.expand(b, d)
        else:
            score = torch.rand(b, d, device=DEV, generator=gen).masked_fill(~trusted, -1.0)
            awake = torch.zeros(b, d, dtype=torch.bool, device=DEV).scatter_(1, score.topk(k, dim=1).indices, True)
        w = awake.float()
        mean = (w[..., None] * pb).sum(1) / w.sum(1, keepdim=True)
        arg = pb.argmax(-1)
        votes = (F.one_hot(arg, c) * awake[..., None]).sum(1)
        pred = mean.argmax(-1) if decide == "mean" else (votes.float() + 0.999 * mean).argmax(-1)
        hits += (pred == yb).sum().item()
        asked += w.sum().item()
        if mode == "table":
            top_votes, plur = votes.max(-1)
            valid = (top_votes >= 2)[:, None] & awake                # only when a real plurality exists
            seen = valid.float().sum(0)
            rate = ((arg == plur[:, None]) & valid).float().sum(0) / seen.clamp_min(1)
            a = 1 - (1 - ETA) ** seen
            rep = (1 - a) * rep + a * rate
    caught = (rep < THETA * rep.median()) if mode == "table" else torch.zeros(d, dtype=torch.bool, device=DEV)
    return {"acc": hits / n, "asked": asked / n, "caught_faulty": (caught & faulty).sum().item(),
            "caught_honest": (caught & ~faulty).sum().item()}


def main():
    t = torch.load("results/pilot_L20_s0/logits_test.pt", map_location=DEV, weights_only=True)
    y, n = t["y"], len(t["y"])
    clean = t["clean"].float().softmax(-1)
    gen = torch.Generator(device=DEV).manual_seed(3)
    fault_p = {
        "F1 输入置零": t["f1_zero"].float().softmax(-1),
        "F2 输入噪声": t["f2_noise"].float().softmax(-1),
        "F3 输出饱和": saturated_probs(n, 8, 100, gen, DEV),
        "F4 权重扰动": t["f4_weight"].float().softmax(-1),
    }
    methods = [("none", "mean"), ("none", "vote"), ("table", "mean"), ("table", "vote"), ("oracle", "mean")]
    conds = [("无故障", None, 0)] + [(name, name, m) for name in fault_p for m in (1, 2, 3)]
    out, pick = {}, torch.Generator().manual_seed(11)
    for label, fname, m in conds:
        sets = [torch.zeros(8, dtype=torch.bool)] if m == 0 else []
        while len(sets) < (1 if m == 0 else 8):
            s = torch.zeros(8, dtype=torch.bool)
            s[torch.randperm(8, generator=pick)[:m]] = True
            sets.append(s)
        res = {}
        for k in (8, 3):
            for mode, decide in methods:
                accs, asked, cf, ch = [], [], [], []
                for si, s in enumerate(sets):
                    faulty = s.to(DEV)
                    p = clean if m == 0 else torch.where(faulty[None, :, None], fault_p[fname], clean)
                    r = run_stream(p, y, faulty, mode, decide, k, seed=100 + si)
                    accs.append(r["acc"]); asked.append(r["asked"]); cf.append(r["caught_faulty"]); ch.append(r["caught_honest"])
                res[f"k{k}_{mode}_{decide}"] = {"acc": sum(accs) / len(accs), "asked": sum(asked) / len(asked),
                                               "caught_faulty": sum(cf) / len(cf), "caught_honest": sum(ch) / len(ch)}
        key = label if m == 0 else f"{label}，{m} 个节点一直坏着"
        out[key] = res
        f = lambda k_, a, b: f"{100 * res[f'k{k_}_{a}_{b}']['acc']:5.1f}"
        tb = res["k8_table_vote"]
        print(f"{key:26s} | 全问: 平均 {f(8, 'none', 'mean')} 投票 {f(8, 'none', 'vote')} 表+平均 {f(8, 'table', 'mean')} 表+投票 {f(8, 'table', 'vote')} 已知 {f(8, 'oracle', 'mean')}"
              f" | 只问3个: 平均 {f(3, 'none', 'mean')} 投票 {f(3, 'none', 'vote')} 表+平均 {f(3, 'table', 'mean')} 表+投票 {f(3, 'table', 'vote')} 已知 {f(3, 'oracle', 'mean')}"
              f" | 认出坏节点 {tb['caught_faulty']:.1f}/{m} 误伤 {tb['caught_honest']:.1f} (只问3个: {res['k3_table_vote']['caught_faulty']:.1f}/{m}, 误伤 {res['k3_table_vote']['caught_honest']:.1f})", flush=True)
    Path("results/reputation.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
