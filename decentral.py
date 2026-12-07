"""A version without a centre (report/tmlr_plan.md, second addendum: Z1-Z6).

    python decentral.py --out results/tmlr_decentral_weak_s0.json results/pilot_L20_s0

Each image lands on a random entry node. The entry node answers together with up to k - 1 neighbours it
trusts; the members of that group hear each other's answers and each updates ITS OWN reputation record
of the others (agreement with the group's plurality, same rule as the central table). There is no global
table and no node that sees everything. Topology: a ring; a node may call its `nb` nearest nodes
(nb = 7: anyone). "Domino" variant: the entry node starts alone and calls one more trusted neighbour at
a time until two answers coincide or 5 nodes are awake.
Two accuracies: over images whose entry node is honest, and over all images (a user who hits a random
entry, possibly a faulty one). CPU only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import rep_ablate as R


@torch.no_grad()
def run_dec(clean, fault, y, sets, k=3, nb=7, mode="table", decide="mean", eta=0.03, theta=0.5, seed=0,
            domino=False, kmax=5, early=1000) -> dict:
    s_n, d = sets.shape
    n, _, c = clean.shape
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=gen)
    idx = torch.arange(d)
    dist = (idx[:, None] - idx[None, :]).abs()
    dist = torch.minimum(dist, d - dist)
    nbmask = (dist > 0) & ((dist <= nb // 2) if nb < d - 1 else (dist > 0))        # (D, D)
    eye = torch.eye(d, dtype=torch.bool)
    rep = torch.ones(s_n, d, d)
    ar = torch.arange(s_n)
    hit_h, cnt_h, hit_all, cost = torch.zeros(s_n), torch.zeros(s_n), torch.zeros(s_n), torch.zeros(s_n)
    hit_e, cnt_e = torch.zeros(s_n), torch.zeros(s_n)
    for t in range(n):
        i = order[t]
        p = torch.where(sets[:, :, None], fault[i][None], clean[i][None])            # S,D,C
        arg = p.argmax(-1)
        e = torch.randint(0, d, (s_n,), generator=gen)
        nbe = nbmask[e]
        if mode == "table":
            r = rep[ar, e]
            med = r.masked_fill(~nbe, float("nan")).nanmedian(dim=1).values
            trusted = nbe & (r >= theta * med[:, None])
        elif mode == "oracle":
            trusted = nbe & ~sets
        else:
            trusted = nbe
        scores = torch.rand(s_n, d, generator=gen).masked_fill(~trusted, -1.0)
        if not domino:
            top = scores.topk(min(k - 1, d - 1), dim=1)
            group = torch.zeros(s_n, d, dtype=torch.bool).scatter_(1, top.indices, top.values >= 0)
            group[ar, e] = True
        else:
            ordr = scores.argsort(dim=1, descending=True)[:, :kmax - 1]
            seq = torch.cat([e[:, None], ordr], 1)                                     # S,kmax
            valid = torch.cat([torch.ones(s_n, 1, dtype=torch.bool), scores.gather(1, ordr) >= 0], 1)
            votes_pref = (F.one_hot(arg.gather(1, seq), c) * valid[..., None]).cumsum(1).max(-1).values
            agree = votes_pref >= 2
            first = torch.where(agree.any(1), agree.float().argmax(1) + 1, valid.sum(1))
            take = (torch.arange(kmax)[None] < first[:, None]) & valid
            group = torch.zeros(s_n, d, dtype=torch.bool).scatter_(1, seq, take)
            group[ar, e] = True
        w = group.float()
        mean = (w[..., None] * p).sum(1) / w.sum(1, keepdim=True)
        votes = (F.one_hot(arg, c) * group[..., None]).sum(1)
        pred = mean.argmax(-1) if decide == "mean" else (votes.float() + 0.999 * mean).argmax(-1)
        ok = (pred == y[i]).float()
        honest_entry = (~sets[ar, e]).float()
        hit_all += ok
        hit_h += ok * honest_entry
        cnt_h += honest_entry
        cost += w.sum(1)
        if t < early:
            hit_e += ok * honest_entry
            cnt_e += honest_entry
        if mode == "table":
            top_votes, plur = votes.max(-1)
            agree_j = (arg == plur[:, None]).float()
            upd = group[:, :, None] & group[:, None, :] & ~eye & (top_votes >= 2)[:, None, None]
            rep = torch.where(upd, (1 - eta) * rep + eta * agree_j[:, None, :], rep)
    out = {"acc_honest_entry": 100 * (hit_h / cnt_h.clamp_min(1)).mean().item(), "acc_any_entry": 100 * (hit_all / n).mean().item(),
           "cost": (cost / n).mean().item(), "acc_honest_entry_first": 100 * (hit_e / cnt_e.clamp_min(1)).mean().item()}
    if mode == "table":
        # how each honest node ends up judging the others
        honest = ~sets
        med = rep.masked_fill(eye[None].expand_as(rep), float("nan")).nanmedian(dim=2).values
        distrust = (rep < theta * med[:, :, None]) & ~eye[None]
        out["faulty_distrusted_by_honest"] = ((distrust & sets[:, None, :]).float().sum(2) * honest.float()).sum(1).div(honest.float().sum(1).clamp_min(1)).mean().item()
        out["honest_distrusted_by_honest"] = ((distrust & honest[:, None, :]).float().sum(2) * honest.float()).sum(1).div(honest.float().sum(1).clamp_min(1)).mean().item()
    return out


def central_first(data, fam, sets, k, first=1000, seed=0) -> float:
    """The central table on a stream of only `first` images (for the learning-speed comparison)."""
    sub = torch.randperm(len(data["y"]), generator=torch.Generator().manual_seed(seed))[:first]
    d2 = {"y": data["y"][sub], "clean": data["clean"][sub], "fam": {fam: data["fam"][fam][sub]}}
    return R.table(d2, fam, sets, k, batch=1)["acc"]


def run_one(run_dir: Path) -> dict:
    data = R.load(run_dir)
    cl, y = data["clean"], data["y"]
    res, t0 = {}, time.time()
    none = torch.zeros(1, 8, dtype=torch.bool)
    conds = [("clean", "f3_sat", none), ("f3_sat_m1", "f3_sat", R.all_sets(1)), ("f3_sat_m3", "f3_sat", R.all_sets(3)),
             ("f2_noise_m3", "f2_noise", R.all_sets(3)), ("f6_perm_m3", "f6_perm", R.all_sets(3)), ("f1_zero_m3", "f1_zero", R.all_sets(3)),
             ("f3c_sat_m3", "f3c_sat", R.all_sets(3))]
    for name, fam, sets in conds:
        f = data["fam"][fam]
        block = {"central": {**R.refs(data, fam, sets, 3), "table": R.table(data, fam, sets, 3, batch=1)["acc"],
                             "table_first": central_first(data, fam, sets, 3)}}
        for nb in (7, 4, 2):
            block[f"nb{nb}"] = {m: run_dec(cl, f, y, sets, k=3, nb=nb, mode=m) for m in ("none", "table", "oracle")}
            block[f"nb{nb}"]["none_vote"] = run_dec(cl, f, y, sets, k=3, nb=nb, mode="none", decide="vote")
        block["domino"] = {m: run_dec(cl, f, y, sets, nb=7, mode=m, decide="vote", domino=True) for m in ("none", "table", "oracle")}
        res[name] = block
        print(f"  {name} done {time.time() - t0:.0f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = {}
    for r in args.runs:
        print(Path(r).name, flush=True)
        out[Path(r).name] = run_one(Path(r))
        Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
