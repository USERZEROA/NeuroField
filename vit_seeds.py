"""Collect the Transformer results of all seeds (report/tmlr_plan.md, section 7). No GPU needed.

    python vit_seeds.py            # writes results/vit_seeds.json and prints the numbers of report/tmlr_vit.md

Sources per seed s:
    parts A and B      results/vit_eval.json (s = 0)            results/vit_eval_s<s>.json (s > 0)
    heavier faults     results/vit_eval_harsher.json (s = 0)    results/vit_eval_harsher_s<s>.json (s > 0)
    part C             results/vit_eval_s<s>.json (all seeds)
Output: the same nested structure as the per-seed files, but every number is replaced by
    {"seeds": [value per seed], "mean": ..., "sd": ...}     (sd = sample standard deviation; null for NaN)
under the keys models / part_a / part_a_harsher / part_b / part_c, plus "derived": the quantities the
predictions V1-V5 are judged on, in percentage points, in the same leaf format.
Per-configuration lists ("...configs") are left out.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

RES = Path("results")
SKIP = {"configs", "every_block_configs", "one_block_configs"}


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def per_seed(s: int) -> dict:
    new = load(RES / f"vit_eval_s{s}.json")
    base = load(RES / "vit_eval.json") if s == 0 else new
    harsher = load(RES / ("vit_eval_harsher.json" if s == 0 else f"vit_eval_harsher_s{s}.json"))
    return {"models": base.get("models"), "part_a": base.get("part_a"), "part_a_harsher": harsher or None,
            "part_b": base.get("part_b"), "part_c": new.get("part_c")}


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def leaf(values: list) -> dict:
    clean = [None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v) for v in values]
    ok = [v for v in clean if v is not None]
    return {"seeds": clean, "mean": statistics.mean(ok) if ok else None,
            "sd": statistics.stdev(ok) if len(ok) > 1 else None}


def agg(items: list):
    """Zip the same structure over seeds; numbers become leaves, strings and mismatched parts are dropped."""
    first = items[0]
    if all(num(x) or x is None for x in items) and any(num(x) for x in items):
        return leaf(items)
    if all(isinstance(x, dict) for x in items):
        keys = [k for k in first if k not in SKIP and all(k in x for x in items)]
        out = {k: agg([x[k] for x in items]) for k in keys}
        return {k: v for k, v in out.items() if v is not None}
    if all(isinstance(x, list) for x in items) and len({len(x) for x in items}) == 1:
        return [agg([x[i] for x in items]) for i in range(len(first))]
    return None


def derived(d: dict) -> dict:
    """Quantities behind V1-V5 for one seed, in percentage points unless named otherwise."""
    out = {}
    pp = lambda v: 100 * v
    if d.get("models"):
        m = d["models"]
        out["V1"] = {"plain": pp(m["plain"]["test"]["acc_single"]), "moe": pp(m["moe"]["test"]["acc_single"]),
                     "bank_single": pp(m["bank"]["test"]["acc_single"]), "bank_all8": pp(m["bank"]["test"]["acc_all_members"])}
    if d.get("part_b"):
        b = d["part_b"]
        v2 = {f"gap_f3_m{m}": b["rules"]["raw"][f"f3_sat_m{m}"]["gap_S2D2_minus_S1D1"]["gap_pp"] for m in (1, 2, 3)}
        v2.update({f"gap_f4_m{m}": b["rules"]["raw"][f"f4_weight_m{m}"]["gap_S2D2_minus_S1D1"]["gap_pp"] for m in (1, 2, 3)})
        v2["gap_clean"] = b["rules"]["raw"]["clean"]["gap_S2D2_minus_S1D1"]["gap_pp"]
        gaps, wrong, caught_all = [], [], True
        for tag, r in b["reputation"].items():
            g = pp(r["k3_oracle_mean"]["acc"] - r["k3_table_mean"]["acc"])
            v2[f"known_minus_table_k3_{tag}"] = g
            gaps.append(g)
            wrong.append(r["k3_table_mean"]["caught_honest"])
            if tag != "clean":
                caught_all &= abs(r["k3_table_mean"]["caught_faulty"] - int(tag[-1])) < 1e-6
        v2.update(known_minus_table_k3_max=max(gaps), wrongly_excluded_k3_max=max(wrong), all_faulty_caught_k3=float(caught_all))
        out["V2"] = v2
    if d.get("part_a"):
        a = d["part_a"]
        out["V3"] = {"clean_moe": pp(a["clean"]["acc"]), "clean_plain": pp(a["plain_reference"]["clean"]),
                     "loss_one_block": pp(a["clean"]["acc"] - a["one_block"]["mean"]["none"]),
                     "loss_every_block": pp(a["clean"]["acc"] - a["every_block"]["mean"]["none"]),
                     "plain_loss_one_block": pp(a["plain_reference"]["clean"] - a["plain_reference"]["one_block"]["fault"]),
                     "plain_loss_every_block": pp(a["plain_reference"]["clean"] - a["plain_reference"]["every_block"]["fault"]),
                     "magnitude_caught_one_block_pct": pp(a["one_block"]["mean"]["magnitude_caught"]),
                     "magnitude_caught_every_block_pct": pp(a["every_block"]["mean"]["magnitude_caught"]),
                     "magnitude_false_one_block": a["one_block"]["mean"]["magnitude_false"],
                     "magnitude_false_every_block": a["every_block"]["mean"]["magnitude_false"],
                     "magnitude_false_clean": a["clean"]["magnitude_false"],
                     "agreement_caught_one_block_pct": pp(a["one_block"]["mean"]["agreement_caught"]),
                     "agreement_caught_every_block_pct": pp(a["every_block"]["mean"]["agreement_caught"]),
                     "agreement_clean_cost": pp(a["clean"]["acc"] - a["clean"]["agreement"]),
                     "agreement_false_clean": a["clean"]["agreement_false"],
                     "known_minus_none_one_block": pp(a["one_block"]["mean"]["oracle"] - a["one_block"]["mean"]["none"]),
                     "known_minus_none_every_block": pp(a["every_block"]["mean"]["oracle"] - a["every_block"]["mean"]["none"]),
                     "cos_all_blocks": a["healthy"]["cos_selected_pair_all_blocks"]}
    if d.get("part_a_harsher"):
        v4 = {}
        for sig in ("3", "10"):
            h = d["part_a_harsher"].get(f"sigma_{sig}")
            if not h:
                continue
            for scope, key in (("one", "one_block_2_experts_per_block"), ("every", "every_block")):
                r = h[key]
                v4[f"s{sig}_{scope}_none"] = pp(r["none"])
                v4[f"s{sig}_{scope}_magnitude"] = pp(r["magnitude"])
                v4[f"s{sig}_{scope}_agreement"] = pp(r["agreement"])
                v4[f"s{sig}_{scope}_known"] = pp(r["oracle"])
                v4[f"s{sig}_{scope}_known_minus_magnitude"] = pp(r["oracle"] - r["magnitude"])
                v4[f"s{sig}_{scope}_known_minus_none"] = pp(r["oracle"] - r["none"])
                v4[f"s{sig}_{scope}_magnitude_caught_pct"] = pp(r["magnitude_caught"])
                v4[f"s{sig}_{scope}_magnitude_false"] = r["magnitude_false"]
                v4[f"s{sig}_{scope}_agreement_caught_pct"] = pp(r["agreement_caught"])
                v4[f"s{sig}_{scope}_agreement_false"] = r["agreement_false"]
                v4[f"s{sig}_{scope}_norm_ratio"] = r["faulty_norm_ratio"]
            v4[f"s{sig}_plain_one"] = pp(h["plain_one_block"])
            v4[f"s{sig}_plain_every"] = pp(h["plain_every_block"])
        out["V4"] = v4
    if d.get("part_c"):
        c = d["part_c"]
        v5 = {}
        ms = c["rules"]["raw"]["members"]["test"]
        v5["conf_honest"] = ms["clean"]["conf"]
        for fam in ("f1_zero", "f2_noise", "f3_sat", "f4_weight"):
            v5[f"{fam}_conf"] = ms[fam]["conf"]
            v5[f"{fam}_same_class_rate"] = ms[fam]["same_class_rate"]
            v5[f"{fam}_acc"] = pp(ms[fam]["acc"])
            for m in (1, 2, 3):
                cond = c["rules"]["raw"]["conditions"][f"{fam}_m{m}"]
                v5[f"gap_{fam}_m{m}"] = cond["gap_S2D2_minus_S1D1"]["gap_pp"]
                v5[f"table_v0_{fam}_m{m}"] = cond["toy_v0_pp"]
                r = c["reputation_all_sets"][f"{fam}_m{m}"]
                for k in (3, 8):
                    v5[f"none_mean_k{k}_{fam}_m{m}"] = pp(r[f"k{k}_none_mean"]["acc"])
                    v5[f"none_vote_k{k}_{fam}_m{m}"] = pp(r[f"k{k}_none_vote"]["acc"])
                    v5[f"table_mean_k{k}_{fam}_m{m}"] = pp(r[f"k{k}_table_mean"]["acc"])
                    v5[f"table_vote_k{k}_{fam}_m{m}"] = pp(r[f"k{k}_table_vote"]["acc"])
                    v5[f"known_k{k}_{fam}_m{m}"] = pp(r[f"k{k}_oracle_mean"]["acc"])
                    v5[f"known_minus_table_k{k}_{fam}_m{m}"] = pp(r[f"k{k}_oracle_mean"]["acc"] - r[f"k{k}_table_mean"]["acc"])
                    v5[f"caught_k{k}_{fam}_m{m}"] = r[f"k{k}_table_mean"]["caught_faulty"]
                    v5[f"wrong_k{k}_{fam}_m{m}"] = r[f"k{k}_table_mean"]["caught_honest"]
        rc = c["reputation_all_sets"]["clean"]
        for k in (3, 8):
            v5[f"clean_none_mean_k{k}"] = pp(rc[f"k{k}_none_mean"]["acc"])
            v5[f"clean_table_mean_k{k}"] = pp(rc[f"k{k}_table_mean"]["acc"])
            v5[f"clean_wrong_k{k}"] = rc[f"k{k}_table_mean"]["caught_honest"]
        v5["gap_clean"] = c["rules"]["raw"]["conditions"]["clean"]["gap_S2D2_minus_S1D1"]["gap_pp"]
        out["V5"] = v5
    return out


def show(name: str, lf: dict, d: int = 1):
    if lf is None:
        return
    vals = ", ".join("nan" if v is None else f"{v:.{d}f}" for v in lf["seeds"])
    sd = "" if lf["sd"] is None else f" ± {lf['sd']:.{d}f}"
    mean = "nan" if lf["mean"] is None else f"{lf['mean']:.{d}f}"
    print(f"   {name:44s} [{vals}]  mean {mean}{sd}")


def main():
    data = {s: per_seed(s) for s in (0, 1, 2)}
    out = {"seeds": [0, 1, 2], "available": {}}
    for part in ("models", "part_a", "part_a_harsher", "part_b", "part_c"):
        have = [s for s in (0, 1, 2) if data[s].get(part)]
        out["available"][part] = have
        if have:
            out[part] = agg([data[s][part] for s in have])
    der = {s: derived(data[s]) for s in (0, 1, 2)}
    out["derived"] = {}
    for v in ("V1", "V2", "V3", "V4", "V5"):
        have = [s for s in (0, 1, 2) if v in der[s]]
        out["available"][f"derived_{v}"] = have
        if have:
            out["derived"][v] = agg([der[s][v] for s in have])
    (RES / "vit_seeds.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("available seeds per part:", out["available"])
    for v, block in out["derived"].items():
        print(f"== {v} (seeds {out['available']['derived_' + v]}) ==")
        for k, lf in block.items():
            show(k, lf, 2 if any(t in k for t in ("conf", "rate", "false", "wrong", "caught_k", "cos", "ratio")) else 1)
    print("wrote results/vit_seeds.json")


if __name__ == "__main__":
    main()
