"""Inline the pilot results into viz/index.html.

    python viz/build_data.py results/pilot_L20_s0 results/pilot_L16_s0

Reads each run's config.json, metrics.json, locate.json and eval.json, thins the curves, and
replaces the block between /*REAL_DATA_START*/ and /*REAL_DATA_END*/ in viz/index.html.
Curve points are stored as integers: cost x 1000, accuracy x 10000.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from plots import cond_label  # noqa: E402

FAMILY_SHORT = {"clean": "无故障", "f1_zero": "F1 输入置零", "f2_noise": "F2 输入噪声", "f3_sat": "F3 输出饱和",
                "f4_weight": "F4 权重扰动", "f5": "F5 局部遮挡"}


def thin(cost, acc, step=0.05):
    pts = sorted(zip(cost, acc))
    out, last = [], None
    for i, (c, a) in enumerate(pts):
        if last is None or c - last >= step or i == len(pts) - 1:
            if out and abs(out[-1][0] - round(c * 1000)) < 1:
                out[-1] = [round(c * 1000), max(out[-1][1], round(a * 10000))]
            else:
                out.append([round(c * 1000), round(a * 10000)])
            last = c
    return out


def gap(g):
    return [g["gap_pp"], g["lo_pp"], g["hi_pp"]]


def build(run: Path) -> dict:
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    met = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    loc = json.loads((run / "locate.json").read_text(encoding="utf-8"))
    ev = json.loads((run / "eval.json").read_text(encoding="utf-8"))
    out = {
        "layout": cfg["layout"], "params": cfg["params_per_direction"], "macs": cfg["macs_per_direction"],
        "epochs": cfg["epochs"], "minutes": round(met["seconds_total"] / 60, 1),
        "valSingle": met["val"]["acc_single_mean"], "valAll8": met["val"]["acc_all8_mean_prob"], "calib": {},
    }
    for calib, block in ev["calibration"].items():
        s5 = block["s5_headline"]
        lblock = loc["calibration"][calib]
        toy = {r["name"]: r for r in lblock["conditions"]}
        conds = []
        for name, c in block["conditions"].items():
            t = toy[name]
            f = t.get("faulty") or {}
            r = c["rules"]
            conds.append({
                "name": name, "label": cond_label(name, c["m"]), "family": c["family"],
                "famLabel": FAMILY_SHORT[c["family"]], "m": round(c["m"], 2),
                "toy": round(t["toy_gap_pp"], 1), "toyNote": bool(t.get("note")),
                "fAcc": None if not f else round(f["acc"], 3), "fConf": None if not f else round(f["conf"], 3),
                "fSame": None if not f else round(f["same_class_rate"], 3),
                "acc8": [round(100 * c["acc_all8_D1"], 1), round(100 * c["acc_all8_D2"], 1)],
                "sv": gap(c["gaps"]["S2D2-S1D1"]), "ls": gap(c["gaps"][f"{s5}-S1D1"]),
                "lv": gap(c["gaps"][f"{s5}-S2D2"]), "lb": gap(c["gaps"][f"{s5}-best_single"]),
                "best": c["best_single"],
                "curves": {
                    "S1D1": thin(r["S1D1"]["cost"], r["S1D1"]["acc"]),
                    "S2D2": thin(r["S2D2"]["cost"], r["S2D2"]["acc"], step=0.0),
                    "S5": thin(r[s5]["cost"], r[s5]["acc"]),
                    "FIX": thin(r["FIXD1"]["cost"], r["FIXD1"]["acc"], step=0.0),
                },
                "votes": [[round(x * 1000), round(a * 10000)] for x, a in zip(r["S2D2"]["cost"][:5], r["S2D2"]["acc"][:5])],
                "oracle": {k: [round(v["cost"], 2), round(100 * v["acc"], 2)] for k, v in c["oracle"].items()},
                "toStability": c["gap_to_stability_pp"],
            })
        h = lblock["honest"]
        out["calib"][calib] = {
            "s5": s5, "honestConf": round(h["conf"], 3), "honestAcc": round(h["acc_single"], 3),
            "ece": round(h["ece"], 3), "conds": conds,
        }
    return out


def main():
    runs = [Path(p) for p in sys.argv[1:]]
    data = {str(d["layout"]): d for d in (build(r) for r in runs)}
    js = "var REAL = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";"
    page = ROOT / "viz" / "index.html"
    html = page.read_text(encoding="utf-8")
    pattern = re.compile(r"/\*REAL_DATA_START\*/.*?/\*REAL_DATA_END\*/", re.S)
    if not pattern.search(html):
        raise SystemExit("markers /*REAL_DATA_START*/ ... /*REAL_DATA_END*/ not found in viz/index.html")
    html = pattern.sub(lambda _: "/*REAL_DATA_START*/" + js + "/*REAL_DATA_END*/", html)
    page.write_text(html, encoding="utf-8")
    print(f"inlined {len(js) / 1024:.0f} KB of results for layouts {sorted(data)} into viz/index.html")


if __name__ == "__main__":
    main()
