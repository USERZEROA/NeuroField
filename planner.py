"""Graph + central planner test.

    python planner.py

The nodes are treated as a graph the centre can reach in any order. A small planner network sees
what the centre knows so far (its current belief, which nodes it has asked, how sure each asked
node was and whether it agreed) and predicts, for every node not yet asked, how much asking it
would help. The centre then asks the best one, and repeats.

Everything is post hoc on frozen models, like the earlier experiments:
  bank20 / bank16   the 8 direction modules of the pilot (results/pilot_L*_s0)
  tree              the 21 nodes of the growing tree without top-down state (results/grow_tree_noctx_s0);
                    the root is always asked first, the other 20 can be asked in any order
The planner is trained on the validation split with hindsight targets (the gain in the true
class's log-probability). All reported numbers are from the test split.

Predictions written before the first run (2026-12-06):
  P1 planner beats a random order by 1 to 3 points at small node counts
  P2 planner beats the best FIXED order by 0 to 1.5 points (the truly input-dependent part)
  P3 with confidence stopping, planner order beats random order by 1 to 2 points at 2-3 nodes
  P4 tree as a graph: planner matches the fixed "root + first level" 58.2% at 5 nodes, not +1 above it
Writes results/planner.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import signals as S

DEV = "cuda"
C = 100


class Setting:
    """outputs O (N, D, C): probabilities for the bank, logits for the tree; `first` = nodes asked before planning."""

    def __init__(self, name, o_val, y_val, o_test, y_test, kind, first, extra_val=None, extra_test=None):
        self.name, self.kind, self.first = name, kind, first
        self.val, self.test = (o_val, y_val, extra_val), (o_test, y_test, extra_test)
        self.d = o_val.shape[1]

    def log_belief(self, total, count):
        """total (..., C) = sum of the asked nodes' outputs, count (..., 1). Returns log-probabilities."""
        if self.kind == "prob":
            return (total / count.clamp_min(1)).clamp_min(1e-12).log() if True else None
        return (total / count.clamp_min(1)).log_softmax(-1)

    def own_conf_arg(self, o):
        p = o if self.kind == "prob" else o.softmax(-1)
        return p.max(-1)


def features(st: Setting, o, mask, extra):
    n, d, _ = o.shape
    count = mask.sum(1, keepdim=True).float()
    total = (mask[..., None].float() * o).sum(1)
    logb = st.log_belief(total, count)
    logb = torch.where(count > 0, logb, torch.full_like(logb, -torch.log(torch.tensor(float(C)))))
    belief = logb.exp()
    conf, arg = st.own_conf_arg(o)
    agree = (arg == belief.argmax(-1, keepdim=True)).float()
    parts = [belief, mask.float(), conf * mask, agree * mask, count / d]
    if extra is not None:
        parts.append(extra)
    return torch.cat(parts, 1), total, count, logb


def gains(st: Setting, o, y, mask, total, count, logb):
    """(N, D) gain in the true class's log-probability from asking each node next."""
    n, d, _ = o.shape
    after = st.log_belief(total[:, None] + o, (count + 1)[:, None])
    yi = y.view(n, 1, 1).expand(n, d, 1)
    return after.gather(2, yi).squeeze(-1) - logb.gather(1, y[:, None])


def random_subsets(st: Setting, n, gen):
    """Random set per image: the fixed first nodes plus a uniformly random number of others."""
    d = st.d
    free = torch.ones(d, dtype=torch.bool, device=DEV)
    free[st.first] = False
    k = torch.randint(0, int(free.sum()), (n, 1), device=DEV, generator=gen)       # 0 .. free-1 extra nodes
    r = torch.rand(n, d, device=DEV, generator=gen).masked_fill(~free, 2.0)
    rank = r.argsort(1).argsort(1)
    mask = (rank < k) & free
    mask[:, st.first] = True
    return mask


class Planner(nn.Module):
    def __init__(self, n_feat, d, use_state=True):
        super().__init__()
        self.use_state = use_state
        self.register_buffer("mu", torch.zeros(n_feat))
        self.register_buffer("sd", torch.ones(n_feat))
        self.net = nn.Sequential(nn.Linear(n_feat, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, d))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)


def static_view(st: Setting, x):
    """Keep only 'which nodes were asked' and the count: a planner that cannot see the input."""
    d = st.d
    z = torch.zeros_like(x)
    z[:, C:C + d] = x[:, C:C + d]
    z[:, C + 3 * d] = x[:, C + 3 * d]
    return z


def train_planner(st: Setting, input_dependent=True, rounds=60, epochs=12, seed=0):
    o, y, extra = st.val
    n = len(y)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    xs, gs, vs = [], [], []
    for _ in range(rounds):
        mask = random_subsets(st, n, gen)
        x, total, count, logb = features(st, o, mask, extra)
        xs.append(x if input_dependent else static_view(st, x))
        gs.append(gains(st, o, y, mask, total, count, logb).clamp(-3, 3))
        vs.append(~mask)
    x, g, v = torch.cat(xs), torch.cat(gs), torch.cat(vs).float()
    torch.manual_seed(seed)
    net = Planner(x.shape[1], st.d).to(DEV)
    net.mu.copy_(x.mean(0))
    net.sd.copy_(x.std(0).clamp_min(1e-6))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        perm = torch.randperm(len(x), device=DEV, generator=gen)
        for i in range(0, len(x), 4096):
            idx = perm[i:i + 4096]
            loss = (F.smooth_l1_loss(net(x[idx]), g[idx], reduction="none") * v[idx]).sum() / v[idx].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def rollout(st: Setting, choose):
    """Ask nodes one at a time on the test split. choose(x, mask, k, o, y, total, count, logb) -> (N,) index.
    Returns per-sample correctness ok (N, K) and belief confidence conf (N, K) after k = n_first .. D nodes."""
    o, y, extra = st.test
    n, d = len(y), st.d
    mask = torch.zeros(n, d, dtype=torch.bool, device=DEV)
    mask[:, st.first] = True
    oks, confs = [], []
    ar = torch.arange(n, device=DEV)
    step = 0
    while True:
        x, total, count, logb = features(st, o, mask, extra)
        if mask[0].sum() > 0:
            oks.append(logb.argmax(-1) == y)
            confs.append(logb.max(-1).values.exp())
        if mask.all():
            break
        j = choose(x, mask, step, o, y, total, count, logb)
        mask[ar, j] = True
        step += 1
    return torch.stack(oks, 1).float(), torch.stack(confs, 1)


def by_planner(net, st, input_dependent=True):
    def choose(x, mask, step, *_):
        xin = x if input_dependent else static_view(st, x)
        return net(xin).masked_fill(mask, -float("inf")).argmax(1)
    return choose


def by_random(gen):
    def choose(x, mask, *_):
        return torch.rand(mask.shape, device=DEV, generator=gen).masked_fill(mask, -1.0).argmax(1)
    return choose


def by_order(order):
    def choose(x, mask, step, *_):
        return torch.full((len(x),), order[step], device=DEV)
    return choose


def by_oracle(st):
    def choose(x, mask, step, o, y, total, count, logb):
        return gains(st, o, y, mask, total, count, logb).masked_fill(mask, -float("inf")).argmax(1)
    return choose


@torch.no_grad()
def greedy_static_order(st: Setting):
    """Best single order for everybody, chosen on validation accuracy by forward selection."""
    o, y, _ = st.val
    n, d = len(y), st.d
    chosen = list(st.first)
    total = o[:, chosen].sum(1) if chosen else torch.zeros(n, C, device=DEV)
    order = []
    while len(chosen) < d:
        best, best_acc = None, -1.0
        for j in range(d):
            if j in chosen:
                continue
            cnt = torch.full((n, 1), float(len(chosen) + 1), device=DEV)
            acc = (st.log_belief(total + o[:, j], cnt).argmax(-1) == y).float().mean().item()
            if acc > best_acc:
                best, best_acc = j, acc
        chosen.append(best)
        order.append(best)
        total = total + o[:, best]
    return order


def stop_curve(ok, conf, n_first):
    """Confidence stopping on top of an asking order: per-sample cost and accuracy for a sweep of thresholds."""
    thr = torch.cat([torch.linspace(0, 1, 101, device=DEV), torch.tensor([float("inf")], device=DEV)])
    ge = conf[..., None] >= thr.view(1, 1, -1)
    ge[:, -1, :] = True
    j = ge.to(torch.uint8).argmax(1)
    return (max(n_first, 1) + j).float(), ok.gather(1, j)


def load_bank(layout):
    run = Path(f"results/pilot_L{layout}_s0")
    v = torch.load(run / "logits_val.pt", map_location=DEV, weights_only=True)
    t = torch.load(run / "logits_test.pt", map_location=DEV, weights_only=True)
    return Setting(f"bank{layout}", v["clean"].float().softmax(-1), v["y"], t["clean"].float().softmax(-1), t["y"], "prob", [])


def load_tree():
    from data import load_cifar100
    from tree import build
    from tree_eval import node_outputs
    ck = torch.load("results/grow_tree_noctx_s0/ckpt.pt", map_location=DEV, weights_only=True)
    model = build(ck["variant"]).to(DEV).to(memory_format=torch.channels_last)
    model.load_state_dict(ck["model"])
    data = load_cifar100(device=DEV)
    hv, zv = node_outputs(model, data["val"][0])
    ht, zt = node_outputs(model, data["test"][0])
    # the centre (root) also brings its own state, i.e. its own look at the thumbnail
    return Setting("tree", zv, data["val"][1], zt, data["test"][1], "logit", [0], hv[:, 0], ht[:, 0])


def main():
    out = {}
    for st in (load_bank(20), load_bank(16), load_tree()):
        n_first = len(st.first)
        plan = train_planner(st, input_dependent=True)
        blind = train_planner(st, input_dependent=False)
        order = greedy_static_order(st)
        gen = torch.Generator(device=DEV).manual_seed(5)
        runs = {
            "planner": rollout(st, by_planner(plan, st)),
            "planner_blind": rollout(st, by_planner(blind, st, input_dependent=False)),
            "static_best": rollout(st, by_order(order)),
            "oracle": rollout(st, by_oracle(st)),
        }
        rnd = [rollout(st, by_random(gen)) for _ in range(10)]
        runs["random"] = (torch.stack([r[0] for r in rnd]).mean(0), None)
        ks = list(range(max(n_first, 1), st.d + 1))
        res = {"nodes": ks, "static_order": order, "acc": {k: [round(v, 4) for v in r[0].mean(0).tolist()] for k, r in runs.items()}}

        # paired bootstrap of planner vs static-best and vs random, at small node counts
        cols = [1, 2, 3] if st.kind == "prob" else [1, 2, 4]          # index into ks: bank k=2,3,4 ; tree k=2,3,5
        if st.kind == "prob":
            cols = [0, 1, 2, 3]                                       # bank k = 1,2,3,4
        gen_b = torch.Generator(device=DEV).manual_seed(0)
        idx = torch.randint(0, len(st.test[1]), (300, len(st.test[1])), device=DEV, generator=gen_b)
        res["gaps"] = {}
        for other in ("static_best", "random", "planner_blind"):
            for cidx in cols:
                d_i = runs["planner"][0][:, cidx] - runs[other][0][:, cidx]
                boot = d_i[idx].mean(1)
                lo, hi = torch.quantile(boot, torch.tensor([0.025, 0.975], device=DEV)).tolist()
                res["gaps"][f"planner-{other}@{ks[cidx]}"] = {"gap_pp": round(100 * d_i.mean().item(), 2), "lo_pp": round(100 * lo, 2), "hi_pp": round(100 * hi, 2)}

        # with confidence stopping on top of the order
        xs = (2.0, 3.0, 4.0) if st.kind == "prob" else (2.0, 3.0, 5.0)
        curves = {}
        for name in ("planner", "static_best"):
            curves[name] = stop_curve(runs[name][0], runs[name][1], n_first)
        cr = [stop_curve(r[0], r[1], n_first) for r in rnd]
        curves["random"] = (torch.stack([c[0] for c in cr]).mean(0), torch.stack([c[1] for c in cr]).mean(0))
        res["stop"] = {"xs": list(xs)}
        for name, (cost_i, ok_i) in curves.items():
            cost, acc = cost_i.mean(0), ok_i.mean(0)
            res["stop"][name] = {"acc_at_xs": [round(v, 4) for v in S.acc_at(cost, acc, xs=xs).tolist()],
                                 "cost": [round(v, 3) for v in cost.tolist()], "acc": [round(v, 4) for v in acc.tolist()]}
        for other in ("static_best", "random"):
            g = S.bootstrap_gap(curves["planner"], curves[other], xs=xs)
            res["stop"][f"planner-{other}"] = {k: round(v, 2) for k, v in g.items()}
        out[st.name] = res

        f = lambda a: " ".join(f"{100 * v:5.1f}" for v in a[:8])
        print(f"\n=== {st.name}: {st.d} nodes, {n_first} asked before planning; best fixed order {order[:8]}")
        print("  nodes asked     :", " ".join(f"{k:5d}" for k in ks[:8]))
        for k in ("random", "static_best", "planner_blind", "planner", "oracle"):
            print(f"  {k:15s} :", f(res["acc"][k]))
        for k, g in res["gaps"].items():
            print(f"  gap {k:28s} {g['gap_pp']:+.2f} [{g['lo_pp']:+.2f}, {g['hi_pp']:+.2f}]")
        print(f"  with confidence stopping, accuracy at average {xs} nodes:")
        for k in ("random", "static_best", "planner"):
            print(f"    {k:12s}", [round(100 * v, 1) for v in res["stop"][k]["acc_at_xs"]])
        for other in ("static_best", "random"):
            g = res["stop"][f"planner-{other}"]
            print(f"    planner - {other:11s} {g['gap_pp']:+.2f} [{g['lo_pp']:+.2f}, {g['hi_pp']:+.2f}]")
    Path("results/planner.json").write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
