"""Collect the hardware-fault census and score the voting rules on its silent instances.

    python hw_eval.py --seeds 0 1 2          # needs hw_census.py; writes results/hw_census.json

For every silent instance (a module whose outputs stay finite but whose accuracy fell by 5 points or
more) the hard-vote minus mean-confidence gap is computed exactly as in robust_eval.py part B: that one
module is faulty for every image, the other seven are fault-free, wake orders and bootstrap seeds are
the same. The only difference: the seven healthy modules use the fault-free outputs of the SAME
storage/compute condition (for example quantised weights in the int8 condition).
Next to each gap: V0 = toy_table.predict_gap, and H = the one-line rule (vote better iff the faulty
module's mean max-probability exceeds the honest modules').
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import torch

import evaluate as E
import signals as S
from toy_table import predict_gap

DEV = "cuda"
CONDS = ("bf16", "fp32", "fp32_ranger", "fp16", "int8")
CATS = ("harmless", "detectable", "silent")


def test_orders(n_val: int = 5000, n_test: int = 10000) -> torch.Tensor:
    """The wake orders robust_eval.py part B uses on the test split."""
    gen = torch.Generator(device=DEV).manual_seed(2026)
    S.make_orders(n_val, E.REPEATS, 8, gen, DEV)
    return S.make_orders(n_test, E.REPEATS, 8, gen, DEV)


@torch.no_grad()
def gap_sv(probs: torch.Tensor, y: torch.Tensor, orders: torch.Tensor, chunk: int = 2500) -> dict:
    """Hard vote (S2 + D2) minus mean confidence (S1 + D1), as evaluate.evaluate_condition computes it."""
    cost = {"conf": [], "votes": []}
    acc = {"conf": [], "votes": []}
    all8 = {"mean": [], "vote": []}
    for a in range(0, len(y), chunk):
        s = S.prefix_stats(probs[a:a + chunk], y[a:a + chunk], orders[a:a + chunk])
        for name, ok in (("conf", "ok_mean"), ("votes", "ok_vote")):
            c_i, a_i = S.stop_matrices(s[name], s[ok], E.thresholds_for(name, s[name]))
            cost[name].append(c_i)
            acc[name].append(a_i)
        all8["mean"].append(s["ok_mean"][..., -1].float().mean(1))
        all8["vote"].append(s["ok_vote"][..., -1].float().mean(1))
    m_conf = (torch.cat(cost["conf"]), torch.cat(acc["conf"]))
    m_vote = (torch.cat(cost["votes"]), torch.cat(acc["votes"]))
    g = {k: round(v, 2) for k, v in S.bootstrap_gap(m_vote, m_conf).items()}
    g["acc_all8_mean"] = round(torch.cat(all8["mean"]).mean().item(), 4)
    g["acc_all8_vote"] = round(torch.cat(all8["vote"]).mean().item(), 4)
    g["acc_mean_rule"] = round(S.acc_at(*S.curve(*m_conf)).mean().item(), 4)
    g["acc_vote_rule"] = round(S.acc_at(*S.curve(*m_vote)).mean().item(), 4)
    return g


def category(i: dict, drop: float = 0.05) -> str:
    if i["nonfinite"] >= 0.01:
        return "detectable"
    return "silent" if i["acc_finite"] <= i["clean_acc"] - drop else "harmless"


def load_instances(run: Path) -> tuple[dict, dict]:
    """cond -> list of instances, cond -> meta (bits per module, fault-free statistics)."""
    inst, meta = {c: [] for c in CONDS}, {}
    bf = json.loads((run / "bitflip.json").read_text(encoding="utf-8"))
    inst["bf16"] = [{"cond": "bf16", **{k: v for k, v in i.items()}} for i in bf["instances"]]
    meta["bf16"] = {"bits_per_module": bf["bits_per_module"]}
    for part, conds in (("fp32", ("fp32", "fp32_ranger")), ("fp16", ("fp16",)), ("int8", ("int8",))):
        f = run / f"hw_part_{part}.json"
        if not f.exists():
            continue
        p = json.loads(f.read_text(encoding="utf-8"))
        for c in conds:
            inst[c] = [i for i in p["instances"] if i["cond"] == c]
            meta[c] = {"bits_per_module": p["bits_per_module"], "clean": p["clean"][c]}
    return inst, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--no-gaps", action="store_true")
    args = ap.parse_args()
    seeds = args.seeds
    out = {"seeds": seeds, "conditions": {}, "transitions": {}, "protected_accuracy": {}, "silent": [], "attrib": {}}
    per_seed = {s: load_instances(Path(f"results/pilot_L20_s{s}")) for s in seeds}

    # ---- census: counts per condition and bit error rate
    for cond in CONDS:
        rows = [i for s in seeds for i in per_seed[s][0][cond]]
        if not rows:
            continue
        bits = per_seed[seeds[0]][1][cond]["bits_per_module"]
        summary = {}
        for ber in sorted({i["ber"] for i in rows}, key=float):
            sub = [i for i in rows if i["ber"] == ber]
            e = {c: sum(1 for i in sub if i["category"] == c) for c in CATS}
            e.update(total=len(sub), flips_per_module=round(bits * float(ber), 1),
                     silent_drop2=sum(1 for i in sub if category(i, 0.02) == "silent"),
                     silent_drop10=sum(1 for i in sub if category(i, 0.10) == "silent"))
            conf = [i["conf_finite"] for i in sub if i["category"] == "silent"]
            if conf:
                e.update(silent_conf_median=round(st.median(conf), 3), silent_conf_over_half=sum(c > 0.5 for c in conf),
                         silent_conf_over_09=sum(c > 0.9 for c in conf),
                         silent_acc_median=round(st.median(i["acc_finite"] for i in sub if i["category"] == "silent"), 3))
            summary[ber] = e
        block = {"bits_per_module": bits, "summary": summary}
        if cond != "bf16":
            block["clean"] = {str(s): per_seed[s][1][cond]["clean"] for s in seeds}
        out["conditions"][cond] = block

    # ---- paired transitions: the same corrupted weights under two conditions
    for a, b in (("bf16", "fp32"), ("fp32", "fp32_ranger")):
        table = {x: {z: 0 for z in CATS} for x in CATS}
        accs = {x: [] for x in CATS}
        by_ber = {}
        for s in seeds:
            ia = {i["key"]: i for i in per_seed[s][0][a]}
            for i in per_seed[s][0][b]:
                if i["key"] in ia:
                    table[ia[i["key"]]["category"]][i["category"]] += 1
                    by_ber.setdefault(i["ber"], {x: {z: 0 for z in CATS} for x in CATS})[ia[i["key"]]["category"]][i["category"]] += 1
                    if i["acc_finite"] is not None and i["nonfinite"] < 0.01:
                        accs[ia[i["key"]]["category"]].append(i["acc_finite"] - i["clean_acc"])
        out["transitions"][f"{a}->{b}"] = {"all": table, "by_ber": by_ber}
        if b == "fp32_ranger":
            out["protected_accuracy"] = {x: {"n_finite": len(v), "mean_change_pp": round(100 * st.mean(v), 2) if v else None,
                                             "median_change_pp": round(100 * st.median(v), 2) if v else None} for x, v in accs.items()}

    # ---- attribution
    for s in seeds:
        f = Path(f"results/pilot_L20_s{s}/hw_part_attrib.json")
        if not f.exists():
            continue
        for i in json.loads(f.read_text(encoding="utf-8"))["instances"]:
            e = out["attrib"].setdefault(f"{i['kind']}/{i['group']}", {c: 0 for c in CATS} | {"total": 0, "nonfinite_mean": 0.0})
            e[i["category"]] += 1
            e["total"] += 1
            e["nonfinite_mean"] += i["nonfinite"]
    for e in out["attrib"].values():
        e["nonfinite_mean"] = round(e["nonfinite_mean"] / max(e["total"], 1), 4)

    # ---- voting rules on the silent instances
    if not args.no_gaps:
        rb = json.loads(Path("results/robust.json").read_text(encoding="utf-8"))
        orders = test_orders()
        for s in seeds:
            run = Path(f"results/pilot_L20_s{s}")
            honest = json.loads((run / "locate.json").read_text(encoding="utf-8"))["calibration"]["raw"]["honest"]["conf"]
            y = torch.load(run / "logits_test.pt", map_location=DEV, weights_only=True)["y"]
            for i in rb["B"]["instances"]:                       # float32 storage, bf16 compute: already scored
                if i["seed"] == s:
                    out["silent"].append({"seed": s, "cond": "bf16", "key": i["key"], "ber": i["ber"], "acc": i["acc"], "conf": i["conf"],
                                          "clean_acc": i["clean_acc"], "toy": i["toy"], "h_sign": 1 if i["conf"] > honest else -1,
                                          "sv": i["sv"]})
            for cond in ("fp32", "fp32_ranger", "fp16", "int8"):
                f = run / f"hw_silent_{cond}.pt"
                if not f.exists():
                    continue
                cache = run / f"hw_gaps_{cond}.json"                 # finished conditions are not recomputed
                if cache.exists() and cache.stat().st_mtime >= f.stat().st_mtime:
                    rows = json.loads(cache.read_text(encoding="utf-8"))
                    out["silent"] += rows
                    print(f"seed {s} {cond}: {len(rows)} silent instances read from cache", flush=True)
                    continue
                silent = torch.load(f, map_location=DEV, weights_only=True)
                rows = []
                if silent:
                    clean = torch.load(run / f"hw_clean_{cond}.pt", map_location=DEV, weights_only=True).float().softmax(-1)
                    meta = {i["key"]: i for i in per_seed[s][0][cond]}
                    for key, z in silent.items():
                        m = meta[key]
                        probs = clean.clone()
                        probs[:, m["direction"]] = z.float().softmax(-1)
                        g = gap_sv(probs, y, orders)
                        rows.append({"seed": s, "cond": cond, "key": key, "ber": m["ber"], "acc": m["acc_finite"],
                                     "conf": m["conf_finite"], "clean_acc": m["clean_acc"],
                                     "toy": round(predict_gap(honest, m["conf_finite"], 1, 0.0), 2),
                                     "h_sign": 1 if m["conf_finite"] > honest else -1,
                                     "sv": {k: g[k] for k in ("gap_pp", "lo_pp", "hi_pp")},
                                     "acc_rules": [g["acc_mean_rule"], g["acc_vote_rule"]]})
                cache.write_text(json.dumps(rows), encoding="utf-8")
                out["silent"] += rows
                print(f"seed {s} {cond}: {len(rows)} silent instances scored", flush=True)
    Path("results/hw_census.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("wrote results/hw_census.json")


if __name__ == "__main__":
    main()
