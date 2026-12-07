"""Evaluate the generalist and specialist teams (report/moe_plan.md).

    python moe_eval.py

For every team in results/team_*_s0: accuracy on the test set under five ways of consulting the
nodes, on clean data and with one node persistently and silently faulty (averaged over which
node it is). Specialist teams consult nodes in the order of the centre's scores and mix them
with the gate weights; the generalist team consults in random order with equal weights.
Writes results/moe_eval.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from data import NUM_CLASSES, load_cifar100, normalize
from faults import perturbed_copy, saturated_probs
from moe import CENTRE_MACS, EXPERT_MACS, N_EXP, Team

DEV = "cuda"
PROTOCOLS = ["single", "pair", "check", "triple", "all8"]


@torch.no_grad()
def outputs(model: Team, x_u8, batch=1000):
    model.eval()
    zs, ss = [], []
    for i in range(0, len(x_u8), batch):
        x = normalize(x_u8[i:i + batch])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zs.append(model.expert_logits(x).float())
            if model.centre is not None:
                ss.append(model.centre_scores(x).float())
    return torch.cat(zs), (torch.cat(ss) if ss else None)


def consult(p, y, order, scores):
    """p (N,8,C) node probabilities, order (N,8) consultation order, scores (N,8) gate scores (zeros = equal weights).
    Returns {protocol: (accuracy, average nodes consulted)}."""
    n, d, c = p.shape
    po = p.gather(1, order[..., None].expand(n, d, c))
    so = scores.gather(1, order)
    arg = po.argmax(-1)

    def mix(k):
        return (so[:, :k].softmax(1)[..., None] * po[:, :k]).sum(1)

    def plurality(k):
        votes = F.one_hot(arg[:, :k], c).sum(1).float()
        return (votes + 0.999 * mix(k)).argmax(-1)

    out = {}
    out["single"] = ((arg[:, 0] == y).float().mean().item(), 1.0)
    out["pair"] = ((mix(2).argmax(-1) == y).float().mean().item(), 2.0)
    agree = arg[:, 0] == arg[:, 1]
    pred = torch.where(agree, arg[:, 0], plurality(3))
    out["check"] = ((pred == y).float().mean().item(), 2.0 + (~agree).float().mean().item())
    out["triple"] = ((plurality(3) == y).float().mean().item(), 3.0)
    out["all8"] = ((mix(d).argmax(-1) == y).float().mean().item(), float(d))
    return out


def evaluate_team(name: str, data) -> dict:
    run = Path(f"results/team_{name}_s0")
    ck = torch.load(run / "ckpt.pt", map_location=DEV, weights_only=True)
    model = Team(with_centre=ck["k"] > 0).to(DEV).to(memory_format=torch.channels_last)
    model.load_state_dict(ck["model"])
    xt, yt = data["test"]
    n = len(yt)
    z, s = outputs(model, xt)
    p = z.softmax(-1)
    bad = Team(with_centre=ck["k"] > 0).to(DEV).to(memory_format=torch.channels_last)
    bad.load_state_dict(ck["model"])
    bad.experts = perturbed_copy(model.experts, sigma=1.0, seed=1234)
    z_bad, _ = outputs(bad, xt)
    gen = torch.Generator(device=DEV).manual_seed(9)
    fault_p = {"F3 输出饱和": saturated_probs(n, N_EXP, NUM_CLASSES, gen, DEV),
               "F4 权重扰动": torch.nan_to_num(z_bad).softmax(-1)}

    specialist = s is not None
    if specialist:
        orders, scores = [s.argsort(1, descending=True)], s
    else:
        orders = [torch.rand(n, N_EXP, device=DEV, generator=gen).argsort(1) for _ in range(5)]
        scores = torch.zeros(n, N_EXP, device=DEV)

    def run_all(pp):
        acc = {k: [0.0, 0.0] for k in PROTOCOLS}
        for o in orders:
            for k, (a, c) in consult(pp, yt, o, scores).items():
                acc[k][0] += a / len(orders)
                acc[k][1] += c / len(orders)
        return acc

    res = {"specialist": specialist, "k_train": ck["k"], "clean": run_all(p), "faults": {}}
    for fname, fp in fault_p.items():
        tot = {k: [0.0, 0.0] for k in PROTOCOLS}
        for e in range(N_EXP):
            bad_mask = torch.zeros(N_EXP, dtype=torch.bool, device=DEV)
            bad_mask[e] = True
            r = run_all(torch.where(bad_mask[None, :, None], fp, p))
            for k in PROTOCOLS:
                tot[k][0] += r[k][0] / N_EXP
                tot[k][1] += r[k][1] / N_EXP
        res["faults"][fname] = tot

    # how specialised are the nodes?
    ok = p.argmax(-1) == yt[:, None]
    diag = {"standalone_acc": ok.float().mean().item(), "any_node_right": ok.any(1).float().mean().item()}
    if specialist:
        top1 = s.argmax(1)
        load = torch.bincount(top1, minlength=N_EXP).float() / n
        in_top = torch.zeros(n, N_EXP, dtype=torch.bool, device=DEV).scatter_(1, s.topk(max(ck["k"], 1), dim=1).indices, True)
        conc = []
        for cls in range(NUM_CLASSES):
            m = yt == cls
            conc.append(torch.bincount(top1[m], minlength=N_EXP).max().item() / m.sum().item())
        diag.update(load_min=load.min().item(), load_max=load.max().item(),
                    acc_when_assigned=ok[in_top].float().mean().item(), acc_when_not_assigned=ok[~in_top].float().mean().item(),
                    class_concentration=sum(conc) / len(conc))
    res["diag"] = diag
    res["macs"] = {k: (v[1] * EXPERT_MACS + (CENTRE_MACS if specialist else 0)) / 1e6 for k, v in res["clean"].items()}
    return res


def main():
    data = load_cifar100(device=DEV)
    out = {"teams": {}, "mono": {}}
    for name in ("gen", "moe2", "moe3", "moe2s"):
        if (Path(f"results/team_{name}_s0") / "ckpt.pt").exists():
            out["teams"][name] = evaluate_team(name, data)
    for m in ("mono16", "mono24", "mono32"):
        f = Path(f"results/grow_{m}_s0")
        if (f / "metrics.json").exists():
            out["mono"][m] = {"acc": json.loads((f / "metrics.json").read_text(encoding="utf-8"))["test"]["acc"],
                              "macs": json.loads((f / "config.json").read_text(encoding="utf-8"))["macs_full"] / 1e6}
    Path("results/moe_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    pc = lambda v: f"{100 * v:5.1f}"
    print("reference whole-image networks:", {k: (round(100 * v["acc"], 1), f"{v['macs']:.0f}M") for k, v in out["mono"].items()})
    for name, r in out["teams"].items():
        d = r["diag"]
        print(f"\n=== {name}  (nodes assigned per image in training: {r['k_train'] or 'none, independent'})")
        print("  a node alone:", pc(d["standalone_acc"]), "| some node right:", pc(d["any_node_right"]),
              ("| when assigned " + pc(d["acc_when_assigned"]) + " / not assigned " + pc(d["acc_when_not_assigned"])
               + f" | load {100 * d['load_min']:.0f}%..{100 * d['load_max']:.0f}% | class concentration {d['class_concentration']:.2f}") if r["specialist"] else "")
        print(f"  {'protocol':8s} {'nodes':>6s} {'MACs':>7s} {'clean':>7s} " + " ".join(f"{k:>12s}" for k in r["faults"]))
        for k in PROTOCOLS:
            print(f"  {k:8s} {r['clean'][k][1]:6.2f} {r['macs'][k]:6.0f}M {pc(r['clean'][k][0]):>7s} "
                  + " ".join(f"{pc(r['faults'][f][k][0]):>12s}" for f in r["faults"]))


if __name__ == "__main__":
    main()
