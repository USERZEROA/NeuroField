"""Inline the Transformer fault-tolerance results into viz/index.html.

    python viz/build_vit_data.py

Reads results/vit_eval.json and results/vit_eval_harsher.json (written by vit_eval.py) and replaces
the block between /*VIT_DATA_START*/ and /*VIT_DATA_END*/. Accuracies are stored in percent.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def pct(v: float) -> float:
    return round(100 * v, 1)


def main():
    ev = json.loads((RES / "vit_eval.json").read_text(encoding="utf-8"))
    hx = json.loads((RES / "vit_eval_harsher.json").read_text(encoding="utf-8"))
    a, b, models = ev["part_a"], ev["part_b"], ev["models"]

    def a_row(strength, block, plain, n):
        return {"s": strength, "none": pct(block["none"]), "mag": pct(block["magnitude"]), "agr": pct(block["agreement"]),
                "oracle": pct(block["oracle"]), "plain": pct(plain), "n": n,
                "magCaught": round(100 * block["magnitude_caught"]), "magFalse": round(block["magnitude_false"], 2),
                "agrCaught": round(100 * block["agreement_caught"]), "agrFalse": round(block["agreement_false"], 2),
                "ratio": round(block["faulty_norm_ratio"], 1)}

    one = [a_row(1, a["one_block"]["mean"], a["plain_reference"]["one_block"]["fault"], len(a["one_block"]["configs"]))]
    every = [a_row(1, a["every_block"]["mean"], a["plain_reference"]["every_block"]["fault"], len(a["every_block"]["configs"]))]
    for s in (3, 10):
        blk = hx[f"sigma_{s}"]
        one.append(a_row(s, blk["one_block_2_experts_per_block"], blk["plain_one_block"], len(blk["one_block_configs"])))
        every.append(a_row(s, blk["every_block"], blk["plain_every_block"], len(blk["every_block_configs"])))

    rules = []
    for name, label in (("clean", "没有"), ("f3_sat_m1", "1 个，输出饱和"), ("f3_sat_m2", "2 个，输出饱和"), ("f3_sat_m3", "3 个，输出饱和"),
                        ("f4_weight_m1", "1 个，权重扰动"), ("f4_weight_m2", "2 个，权重扰动"), ("f4_weight_m3", "3 个，权重扰动")):
        r = b["rules"]["raw"][name]
        g = r["gap_S2D2_minus_S1D1"]
        rules.append({"label": label, "mean": pct(r["S1D1"]), "vote": pct(r["S2D2"]),
                      "gap": [round(g["gap_pp"], 1), round(g["lo_pp"], 1), round(g["hi_pp"], 1)]})

    rep = []
    for tag, label, m in (("clean", "没有", 0), ("f3_sat_x1", "1 个，输出饱和", 1), ("f3_sat_x2", "2 个，输出饱和", 2), ("f3_sat_x3", "3 个，输出饱和", 3),
                          ("f4_weight_x1", "1 个，权重扰动", 1), ("f4_weight_x2", "2 个，权重扰动", 2), ("f4_weight_x3", "3 个，权重扰动", 3)):
        r = b["reputation"][tag]
        row = {"label": label, "m": m}
        for k in (3, 8):
            row[f"k{k}"] = {"nm": pct(r[f"k{k}_none_mean"]["acc"]), "nv": pct(r[f"k{k}_none_vote"]["acc"]),
                            "tm": pct(r[f"k{k}_table_mean"]["acc"]), "tv": pct(r[f"k{k}_table_vote"]["acc"]),
                            "or": pct(r[f"k{k}_oracle_mean"]["acc"]),
                            "caught": round(r[f"k{k}_table_mean"]["caught_faulty"], 2),
                            "wrong": round(r[f"k{k}_table_mean"]["caught_honest"], 2)}
        rep.append(row)

    shares = [{"x": 0.0, "label": "0", "plain": [pct(models["plain"]["test"]["acc_single"])] * 3}]
    names = {"0.03125": "1/32", "0.06250": "1/16", "0.12500": "1/8", "0.25000": "2/8", "0.37500": "3/8"}
    for key, v in b["plain_random_share_of_all_weights"].items():
        shares.append({"x": float(key), "label": names[key], "plain": [pct(v["mean"]), pct(v["min"]), pct(v["max"])]})
    bank = [{"x": m / 8, "label": "0" if m == 0 else f"{m}/8", **{f"k{k}{short}": pct(b["reputation"][tag][f"k{k}_{key}"]["acc"])
                                                                for k in (3, 8) for short, key in (("nm", "none_mean"), ("nv", "none_vote"), ("tm", "table_mean"))}}
            for m, tag in ((0, "clean"), (1, "f4_weight_x1"), (2, "f4_weight_x2"), (3, "f4_weight_x3"))]

    data = {
        "models": {"plain": pct(models["plain"]["test"]["acc_single"]), "moe": pct(models["moe"]["test"]["acc_single"]),
                   "bank1": pct(models["bank"]["test"]["acc_single"]), "bank8": pct(models["bank"]["test"]["acc_all_members"]),
                   "macs": [round(models[k]["macs_total"] / 1e6, 1) for k in ("plain", "moe", "bank")], "epochs": models["plain"]["epochs"]},
        "A": {"clean": {"none": pct(a["clean"]["acc"]), "mag": pct(a["clean"]["magnitude"]), "agr": pct(a["clean"]["agreement"]),
                        "agrFalse": a["clean"]["agreement_false"], "plain": pct(a["plain_reference"]["clean"])},
              "cos": round(a["healthy"]["cos_selected_pair_all_blocks"], 2),
              "cosByBlock": [round(x["mean"], 2) for x in a["healthy"]["cos_selected_pair_by_block"]],
              "one": one, "every": every},
        "B": {"honestConf": round(b["members"]["conf_honest"], 2), "f4Conf": round(b["members"]["f4_conf"], 2),
              "rules": rules, "rep": rep, "shares": shares, "bank": bank},
    }
    js = "var VIT = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";"
    page = ROOT / "viz" / "index.html"
    html = page.read_text(encoding="utf-8")
    pattern = re.compile(r"/\*VIT_DATA_START\*/.*?/\*VIT_DATA_END\*/", re.S)
    if not pattern.search(html):
        raise SystemExit("markers /*VIT_DATA_START*/ ... /*VIT_DATA_END*/ not found in viz/index.html")
    page.write_text(pattern.sub(lambda _: "/*VIT_DATA_START*/" + js + "/*VIT_DATA_END*/", html), encoding="utf-8")
    print(f"inlined {len(js) / 1024:.1f} KB of Transformer results into viz/index.html")
    print(json.dumps(data["A"], ensure_ascii=False))
    print(json.dumps(data["B"]["bank"], ensure_ascii=False), json.dumps(data["B"]["shares"], ensure_ascii=False))


if __name__ == "__main__":
    main()
