"""Robustness of the two standing conclusions (report/robust_plan.md).

    python robust_eval.py --seeds 0 1 2

Needs, for every seed s: results/pilot_L20_s<s>/ with eval.json and locate.json (evaluate.py),
bitflip.json and bitflip_silent_test.pt (robust_cache.py). Writes results/robust.json.

Part A  seeds: the per-condition gaps of evaluate.py, summarised across seeds.
Part B  bit flips: how many are harmless / detectable / silent, and for every silent instance the
        voting-rule gaps with that one module persistently faulty, next to the toy prediction.
        The learned stopping rule is trained on F1-F5 only, so bit flips are a fault it never saw.
Part C  reputation table: persistent F1-F4 (every choice of 1, 2 or 3 faulty nodes), persistent silent
        bit-flip faults, intermittent faults (every pair of nodes).
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

import evaluate as E
import signals as S
from faults import saturated_probs
from reputation_fast import DEV, all_sets, intermittent_state, persistent_state, run_fast
from toy_table import predict_gap

FAMILIES = {"f1_zero": "F1 输入置零", "f2_noise": "F2 输入噪声", "f3_sat": "F3 输出饱和", "f4_weight": "F4 权重扰动"}


def part_a(seeds):
    evs = {s: json.loads(Path(f"results/pilot_L20_s{s}/eval.json").read_text(encoding="utf-8")) for s in seeds}
    locs = {s: json.loads(Path(f"results/pilot_L20_s{s}/locate.json").read_text(encoding="utf-8")) for s in seeds}
    out = {}
    for calib in ("raw", "temp"):
        rows = {}
        names = list(evs[seeds[0]]["calibration"][calib]["conditions"])
        for name in names:
            sv, ls, lb = [], [], []
            for s in seeds:
                blk = evs[s]["calibration"][calib]
                c, s5 = blk["conditions"][name], blk["s5_headline"]
                sv.append(c["gaps"]["S2D2-S1D1"]["gap_pp"])
                ls.append(c["gaps"][f"{s5}-S1D1"]["gap_pp"])
                lb.append(c["gaps"][f"{s5}-best_single"]["gap_pp"])
            sd = lambda v: statistics.stdev(v) if len(v) > 1 else 0.0
            rows[name] = {"sv": sv, "sv_mean": statistics.mean(sv), "sv_sd": sd(sv),
                          "same_sign": all(v > 0 for v in sv) or all(v < 0 for v in sv),
                          "ls": ls, "ls_mean": statistics.mean(ls), "lb": lb, "lb_mean": statistics.mean(lb)}
        hits = {}
        for s in seeds:
            toy = {r["name"]: r for r in locs[s]["calibration"][calib]["conditions"]}
            call = lambda g: "vote" if g >= 1 else "conf" if g <= -1 else "near"
            ok = tot = 0
            for name in names:
                if toy[name].get("note"):
                    continue
                tot += 1
                ok += call(evs[s]["calibration"][calib]["conditions"][name]["gaps"]["S2D2-S1D1"]["gap_pp"]) == call(toy[name]["toy_gap_pp"])
            hits[s] = [ok, tot]
        acc = {s: evs[s]["calibration"][calib]["conditions"]["clean"]["acc_all8_D1"] for s in seeds}
        out[calib] = {"conditions": rows, "toy_hits": hits, "clean_all8": acc,
                      "s5_headline": {s: evs[s]["calibration"][calib]["s5_headline"] for s in seeds}}
    return out


def part_b(seeds):
    out = {"summary": {}, "instances": []}
    for s in seeds:
        run = Path(f"results/pilot_L20_s{s}")
        bf = json.loads((run / "bitflip.json").read_text(encoding="utf-8"))
        for ber in sorted({i["ber"] for i in bf["instances"]}, key=float):
            rows = [i for i in bf["instances"] if i["ber"] == ber]
            cnt = out["summary"].setdefault(ber, {"harmless": 0, "detectable": 0, "silent": 0, "total": 0,
                                                 "flips_per_module": bf["bits_per_module"] * float(ber)})
            for i in rows:
                cnt[i["category"]] += 1
                cnt["total"] += 1
        silent = torch.load(run / "bitflip_silent_test.pt", map_location=DEV, weights_only=True)
        if not silent:
            continue
        val, test = E.load_store(run, "val"), E.load_store(run, "test")
        temps = torch.ones(8, device=DEV)
        gen = torch.Generator(device=DEV).manual_seed(2026)
        orders_val = S.make_orders(len(val["y"]), E.REPEATS, 8, gen, DEV)
        orders_test = S.make_orders(len(test["y"]), E.REPEATS, 8, gen, DEV)
        conds_val = E.build_conditions(val, temps, seed=11)        # F1-F5 only: bit flips stay unseen
        nets = {k: S.train_stopnet(*E.stopnet_training_set(conds_val, val["y"], orders_val, k)) for k in ("dec_mean", "dec_vote")}
        s5 = json.loads((run / "eval.json").read_text(encoding="utf-8"))["calibration"]["raw"]["s5_headline"]
        honest_conf = json.loads((run / "locate.json").read_text(encoding="utf-8"))["calibration"]["raw"]["honest"]["conf"]
        clean = E.to_probs(test["clean"], temps)
        meta = {i["key"]: i for i in bf["instances"]}
        for key, z in silent.items():
            m = meta[key]
            d = m["direction"]
            mask = torch.zeros(len(test["y"]), 8, dtype=torch.bool, device=DEV)
            mask[:, d] = True
            probs = clean.clone()
            probs[:, d] = z.float().softmax(-1)
            r = E.evaluate_condition({"name": key, "family": "bitflip", "m": 1, "probs": probs, "mask": mask},
                                     test["y"], orders_test, nets)
            out["instances"].append({
                "seed": s, "key": key, "ber": m["ber"], "acc": m["acc_finite"], "conf": m["conf_finite"],
                "clean_acc": m["clean_acc"], "toy": round(predict_gap(honest_conf, m["conf_finite"], 1, 0.0), 2),
                "sv": r["gaps"]["S2D2-S1D1"], "ls": r["gaps"][f"{s5}-S1D1"], "lv": r["gaps"][f"{s5}-S2D2"],
                "lb": r["gaps"][f"{s5}-best_single"], "acc_all8": [r["acc_all8_D1"], r["acc_all8_D2"]]})
    return out


def part_c(seeds):
    out = {}
    methods = [("none", "mean"), ("none", "vote"), ("table", "mean"), ("table", "vote"), ("oracle", "mean")]
    for s in seeds:
        run = Path(f"results/pilot_L20_s{s}")
        t = torch.load(run / "logits_test.pt", map_location=DEV, weights_only=True)
        y, n = t["y"], len(t["y"])
        clean = t["clean"].float().softmax(-1)
        gen = torch.Generator(device=DEV).manual_seed(3)
        fault_p = {"f1_zero": t["f1_zero"].float().softmax(-1), "f2_noise": t["f2_noise"].float().softmax(-1),
                   "f3_sat": saturated_probs(n, 8, 100, gen, DEV), "f4_weight": t["f4_weight"].float().softmax(-1)}
        res = {}

        def run_all(state, fault, tag, truth=None, table_batch=50):
            r = {}
            for k in (3, 8):
                for mode, decide in methods:
                    acc, asked, rep = run_fast(clean, fault, y, state, mode, decide, k, seed=100 + s,
                                               batch=table_batch if mode == "table" else 50)
                    e = {"acc": acc.mean().item(), "asked": asked.mean().item()}
                    if mode == "table" and truth is not None:
                        caught = rep < 0.5 * rep.median(dim=1, keepdim=True).values
                        e["caught_faulty"] = (caught & truth).float().sum(1).mean().item()
                        e["caught_honest"] = (caught & ~truth).float().sum(1).mean().item()
                    r[f"k{k}_{mode}_{decide}"] = e
            res[tag] = r

        none = torch.zeros(1, 8, dtype=torch.bool, device=DEV)
        run_all(persistent_state(none, n), clean, "clean", none)
        for fam, fp in fault_p.items():
            for m in (1, 2, 3):
                sets = all_sets(m)                                  # every choice of faulty nodes: 8, 28, 56
                run_all(persistent_state(sets, n), fp, f"{fam}_m{m}", sets)
        # persistent silent bit-flip faults: one faulty module per setting
        silent = torch.load(run / "bitflip_silent_test.pt", map_location=DEV, weights_only=True)
        meta = {i["key"]: i for i in json.loads((run / "bitflip.json").read_text(encoding="utf-8"))["instances"]}
        # Instances that hit different directions share one run (one fault setting each), to save time.
        groups: list[list[str]] = []
        for key in silent:
            for g in groups:
                if all(meta[o]["direction"] != meta[key]["direction"] for o in g):
                    g.append(key)
                    break
            else:
                groups.append([key])
        acc_bf = {}
        for g in groups:
            fp = clean.clone()
            sets = torch.zeros(len(g), 8, dtype=torch.bool, device=DEV)
            for i, key in enumerate(g):
                d = meta[key]["direction"]
                fp[:, d] = silent[key].float().softmax(-1)
                sets[i, d] = True
            run_all(persistent_state(sets, n), fp, "_tmp", sets)
            for name, e in res.pop("_tmp").items():
                for kk, v in e.items():
                    acc_bf.setdefault(name, {}).setdefault(kk, []).append((v, len(g)))
        if acc_bf:
            res["bitflip_silent_m1"] = {name: {kk: sum(v * w for v, w in vs) / sum(w for _, w in vs) for kk, vs in e.items()}
                                        for name, e in acc_bf.items()}
            res["bitflip_silent_m1"]["instances"] = len(silent)
        # intermittent output saturation on 2 nodes, faulty 30% of the time
        # The table is updated every 5 images here (every 50 elsewhere), so it can react inside a burst.
        sets = all_sets(2)
        for burst in (1, 20, 200, 2000):
            st = intermittent_state(sets, n, float(burst), 0.3, seed=500 + burst + s)
            run_all(st, fault_p["f3_sat"], f"intermittent_b{burst}", table_batch=5)
            r = res[f"intermittent_b{burst}"]
            for k in (3, 8):
                base, top = r[f"k{k}_none_mean"]["acc"], r[f"k{k}_oracle_mean"]["acc"]
                r[f"k{k}_recovered"] = (r[f"k{k}_table_mean"]["acc"] - base) / max(top - base, 1e-9)
                # stricter: the better no-table rule against the better table rule
                base2 = max(base, r[f"k{k}_none_vote"]["acc"])
                best = max(r[f"k{k}_table_mean"]["acc"], r[f"k{k}_table_vote"]["acc"])
                r[f"k{k}_recovered_strict"] = (best - base2) / max(top - base2, 1e-9)
        out[s] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    seeds = args.seeds
    out = {"seeds": seeds, "A": part_a(seeds), "B": part_b(seeds), "C": part_c(seeds)}
    Path("results/robust.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")

    print("== A. seeds ==")
    for calib in ("raw", "temp"):
        a = out["A"][calib]
        print(f"[{calib}] clean all-8 accuracy per seed {({s: round(100 * v, 1) for s, v in a['clean_all8'].items()})}; "
              f"toy hits {a['toy_hits']}; S5 headline {a['s5_headline']}")
        for name, r in a["conditions"].items():
            print(f"  {name:22s} vote-conf {[round(v, 1) for v in r['sv']]} mean {r['sv_mean']:+.1f} sd {r['sv_sd']:.1f} "
                  f"{'same sign' if r['same_sign'] else 'SIGN FLIPS'} | S5-conf mean {r['ls_mean']:+.1f} | S5-best mean {r['lb_mean']:+.1f} {[round(v, 1) for v in r['lb']]}")
    print("== B. bit flips ==")
    for ber, c in out["B"]["summary"].items():
        print(f"  ber {ber} (~{c['flips_per_module']:.0f} flips per module): harmless {c['harmless']}/{c['total']}, "
              f"detectable {c['detectable']}/{c['total']}, silent {c['silent']}/{c['total']}")
    inst = out["B"]["instances"]
    if inst:
        import math
        xs, ys = [i["toy"] for i in inst], [i["sv"]["gap_pp"] for i in inst]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
        corr = cov / math.sqrt(max(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys), 1e-12))
        print(f"  {len(inst)} silent instances; toy prediction vs measured vote-conf gap: correlation {corr:.2f}; "
              f"mean measured vote-conf {my:+.2f}, S5-conf {sum(i['ls']['gap_pp'] for i in inst) / len(inst):+.2f}, "
              f"S5-vote {sum(i['lv']['gap_pp'] for i in inst) / len(inst):+.2f}, S5-best {sum(i['lb']['gap_pp'] for i in inst) / len(inst):+.2f}")
        for i in sorted(inst, key=lambda r: r["conf"]):
            print(f"    seed {i['seed']} {i['key']:10s} acc {i['acc']:.2f} conf {i['conf']:.2f} | toy {i['toy']:+5.1f} measured {i['sv']['gap_pp']:+5.1f} "
                  f"[{i['sv']['lo_pp']:+.1f},{i['sv']['hi_pp']:+.1f}] | S5-conf {i['ls']['gap_pp']:+5.1f} S5-vote {i['lv']['gap_pp']:+5.1f}")
    print("== C. reputation table (3 nodes asked) ==")
    f = lambda r, k: f"{100 * r[k]['acc']:5.1f}"
    for s, res in out["C"].items():
        print(f" seed {s}")
        for tag, r in res.items():
            extra = ""
            if "k3_recovered" in r:
                extra = (f" recovered {100 * r['k3_recovered']:.0f}% (all asked: {100 * r['k8_recovered']:.0f}%)"
                         f" strict {100 * r['k3_recovered_strict']:.0f}% (all asked: {100 * r['k8_recovered_strict']:.0f}%)")
            if "caught_faulty" in r.get("k3_table_mean", {}):
                extra += f" caught {r['k3_table_mean']['caught_faulty']:.1f} wrongly {r['k3_table_mean']['caught_honest']:.1f}"
            print(f"  {tag:20s} mean {f(r, 'k3_none_mean')} vote {f(r, 'k3_none_vote')} table {f(r, 'k3_table_mean')} "
                  f"known {f(r, 'k3_oracle_mean')} | asked {r['k3_table_mean']['asked']:.2f}{extra}")


if __name__ == "__main__":
    main()
