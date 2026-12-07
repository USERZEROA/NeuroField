"""Inline the robustness results into viz/index.html.

    python viz/build_robust_data.py

Reads results/robust.json and, for the reference faults in the confidence figure, each seed's
locate.json and eval.json. Replaces the block between /*ROBUST_DATA_START*/ and /*ROBUST_DATA_END*/.
Also prints the summary numbers quoted in the page text.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from plots import cond_label  # noqa: E402
from toy_table import predict_gap  # noqa: E402

FAULT = {"f1_zero": "输入置零", "f2_noise": "输入噪声", "f3_sat": "输出饱和", "f4_weight": "权重扰动"}
REP_ROWS = [("clean", "没有"), ("f3_sat_m1", "1 个，输出饱和"), ("f3_sat_m2", "2 个，输出饱和"), ("f3_sat_m3", "3 个，输出饱和"),
            ("f4_weight_m3", "3 个，权重扰动"), ("f2_noise_m3", "3 个，输入噪声"), ("f1_zero_m2", "2 个，输入置零"),
            ("f1_zero_m3", "3 个，输入置零"), ("bitflip_silent_m1", "1 个，静默的位翻转")]


def call(g: float) -> str:
    return "vote" if g >= 1 else "conf" if g <= -1 else "near"


def corr(xs, ys) -> float:
    mx, my = statistics.mean(xs), statistics.mean(ys)
    den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / den if den > 0 else float("nan")


def main():
    rb = json.loads((ROOT / "results" / "robust.json").read_text(encoding="utf-8"))
    seeds = rb["seeds"]
    runs = {s: ROOT / "results" / f"pilot_L20_s{s}" for s in seeds}
    locs = {s: json.loads((runs[s] / "locate.json").read_text(encoding="utf-8")) for s in seeds}
    evs = {s: json.loads((runs[s] / "eval.json").read_text(encoding="utf-8")) for s in seeds}
    single = []          # single-module accuracy on the test split, mean over the 8 directions
    for s in seeds:
        bf = json.loads((runs[s] / "bitflip.json").read_text(encoding="utf-8"))["instances"]
        per_dir = {i["direction"]: i["clean_acc"] for i in bf}
        single.append(round(100 * statistics.mean(per_dir.values()), 1))

    # A: seeds
    a_out = {}
    for calib, blk in rb["A"].items():
        conds = []
        for name, r in blk["conditions"].items():
            fam = "clean" if name == "clean" else "f5" if name.startswith("f5_") else name.rsplit("_m", 1)[0]
            conds.append({"name": name, "label": cond_label(name, None), "family": fam,
                          "sv": [round(v, 2) for v in r["sv"]], "ls": [round(v, 2) for v in r["ls"]],
                          "lb": [round(v, 2) for v in r["lb"]]})
        a_out[calib] = {"conds": conds, "hits": [blk["toy_hits"][str(s)] for s in seeds],
                        "all8": [round(100 * blk["clean_all8"][str(s)], 1) for s in seeds],
                        "s5": [blk["s5_headline"][str(s)] for s in seeds]}

    # B: bit flips
    b = rb["B"]
    summary = [{"ber": ber, "flips": round(c["flips_per_module"]), "harmless": c["harmless"],
                "detectable": c["detectable"], "silent": c["silent"], "total": c["total"]} for ber, c in b["summary"].items()]
    inst = [{"seed": i["seed"], "ber": i["ber"], "acc": round(100 * i["acc"], 1), "conf": round(i["conf"], 3),
             "clean": round(100 * i["clean_acc"], 1), "toy": round(i["toy"], 1),
             "sv": [i["sv"]["gap_pp"], i["sv"]["lo_pp"], i["sv"]["hi_pp"]],
             "ls": i["ls"]["gap_pp"], "lv": i["lv"]["gap_pp"], "lb": i["lb"]["gap_pp"]} for i in b["instances"]]
    honest = statistics.mean(locs[s]["calibration"]["raw"]["honest"]["conf"] for s in seeds)
    grid = [0.05 + 0.02 * k for k in range(48)]
    curve = [[round(q, 2), round(predict_gap(honest, q, 1, 0.0), 2)] for q in grid if q <= 0.99]
    refs = []
    for s in seeds:
        toy = {r["name"]: r for r in locs[s]["calibration"]["raw"]["conditions"]}
        for fam, label in FAULT.items():
            name = f"{fam}_m1"
            g = evs[s]["calibration"]["raw"]["conditions"][name]["gaps"]["S2D2-S1D1"]
            refs.append({"seed": s, "fam": fam, "label": label, "conf": round(toy[name]["faulty"]["conf"], 3),
                         "toy": round(toy[name]["toy_gap_pp"], 1), "sv": [g["gap_pp"], g["lo_pp"], g["hi_pp"]]})
    stats = {}
    if inst:
        xs, ys = [i["toy"] for i in b["instances"]], [i["sv"]["gap_pp"] for i in b["instances"]]   # unrounded
        quiet = [i for i in inst if i["conf"] < 0.5]
        stats = {"n": len(inst), "corr": round(corr(xs, ys), 2), "mae": round(statistics.mean(abs(a - c) for a, c in zip(xs, ys)), 2),
                 "sameSign": sum(1 for a, c in zip(xs, ys) if (a > 0) == (c > 0)), "sameCall": sum(1 for a, c in zip(xs, ys) if call(a) == call(c)),
                 "quiet": len(quiet), "confBetter": sum(1 for i in inst if i["sv"][2] < 0), "voteBetter": sum(1 for i in inst if i["sv"][1] > 0),
                 "meanSv": round(statistics.mean(ys), 2), "meanLs": round(statistics.mean(i["ls"] for i in inst), 2),
                 "meanLv": round(statistics.mean(i["lv"] for i in inst), 2), "meanLb": round(statistics.mean(i["lb"] for i in inst), 2),
                 "minLb": round(min(i["lb"] for i in inst), 2), "maxLb": round(max(i["lb"] for i in inst), 2)}
        if len(quiet) > 2:
            stats["corrQuiet"] = round(corr([i["toy"] for i in quiet], [i["sv"][0] for i in quiet]), 2)

    # C: reputation table
    c_all = rb["C"]

    def cell(tag, key, field="acc"):
        vals = [c_all[str(s)][tag][key][field] for s in seeds if tag in c_all[str(s)] and field in c_all[str(s)][tag].get(key, {})]
        return vals

    rows = []
    for tag, label in REP_ROWS:
        if not any(tag in c_all[str(s)] for s in seeds):
            continue
        row = {"tag": tag, "label": label, "m": 0 if tag == "clean" else int(tag.rsplit("_m", 1)[1])}
        for k in (3, 8):
            e = {}
            for short, key in (("nm", "none_mean"), ("nv", "none_vote"), ("tm", "table_mean"), ("tv", "table_vote"), ("or", "oracle_mean")):
                v = cell(tag, f"k{k}_{key}")
                e[short] = [round(100 * statistics.mean(v), 1), round(100 * min(v), 1), round(100 * max(v), 1)]
            e["asked"] = round(statistics.mean(cell(tag, f"k{k}_table_mean", "asked")), 2)
            cf, ch = cell(tag, f"k{k}_table_mean", "caught_faulty"), cell(tag, f"k{k}_table_mean", "caught_honest")
            e["caught"] = round(statistics.mean(cf), 2) if cf else None
            e["wrong"] = round(max(ch), 2) if ch else None
            row[f"k{k}"] = e
        rows.append(row)
    inter = []
    for burst in (1, 20, 200, 2000):
        tag = f"intermittent_b{burst}"
        row = {"burst": burst}
        for k in (3, 8):
            # rec: the better table rule against the better no-table rule; recLoose: mean decision on both sides
            rec = [round(100 * c_all[str(s)][tag][f"k{k}_recovered_strict"], 1) for s in seeds]
            loose = [round(100 * c_all[str(s)][tag][f"k{k}_recovered"], 1) for s in seeds]
            row[f"k{k}"] = {"rec": rec, "recLoose": loose, "nm": round(100 * statistics.mean(cell(tag, f"k{k}_none_mean")), 1),
                            "nv": round(100 * statistics.mean(cell(tag, f"k{k}_none_vote")), 1),
                            "tm": round(100 * statistics.mean(cell(tag, f"k{k}_table_mean")), 1),
                            "tv": round(100 * statistics.mean(cell(tag, f"k{k}_table_vote")), 1),
                            "or": round(100 * statistics.mean(cell(tag, f"k{k}_oracle_mean")), 1)}
        inter.append(row)

    data = {"seeds": seeds, "single": single,
            "A": a_out, "B": {"summary": summary, "inst": inst, "curve": curve, "honest": round(honest, 3), "refs": refs, "stats": stats},
            "C": {"rows": rows, "inter": inter}}
    js = "var ROBUST = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";"
    page = ROOT / "viz" / "index.html"
    html = page.read_text(encoding="utf-8")
    pattern = re.compile(r"/\*ROBUST_DATA_START\*/.*?/\*ROBUST_DATA_END\*/", re.S)
    if not pattern.search(html):
        raise SystemExit("markers /*ROBUST_DATA_START*/ ... /*ROBUST_DATA_END*/ not found in viz/index.html")
    page.write_text(pattern.sub(lambda _: "/*ROBUST_DATA_START*/" + js + "/*ROBUST_DATA_END*/", html), encoding="utf-8")
    print(f"inlined {len(js) / 1024:.0f} KB of robustness results for seeds {seeds} into viz/index.html")
    print("single-module test accuracy per seed:", data["single"], "| all-8 on test (temp):", a_out["temp"]["all8"])
    print("bit-flip statistics:", json.dumps(stats))


if __name__ == "__main__":
    main()
