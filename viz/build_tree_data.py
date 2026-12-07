"""Inline the growing-tree results into viz/index.html.

    python viz/build_tree_data.py

Reads results/grow_*_s0 and replaces the block between /*TREE_DATA_START*/ and /*TREE_DATA_END*/.
Curve points are integers: average node count x 1000, accuracy x 10000.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "grow"   # "smoke" only for testing the page


def load(name: str, file: str):
    p = RES / f"{PREFIX}_{name}_s0" / file
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def thin(cost, acc, step=0.15):
    pts = sorted(zip(cost, acc))
    out, last = [], None
    for i, (c, a) in enumerate(pts):
        if last is None or c - last >= step or i == len(pts) - 1:
            if out and out[-1][0] == round(c * 1000):
                out[-1][1] = max(out[-1][1], round(a * 10000))
            else:
                out.append([round(c * 1000), round(a * 10000)])
            last = c
    return out


def tree_block(name: str):
    ev, met, cfg = load(name, "tree_eval.json"), load(name, "metrics.json"), load(name, "config.json")
    if not (ev and met and cfg):
        return None
    return {
        "fixed": {k: round(100 * v, 2) for k, v in ev["fixed"].items()},
        "curves": {k: thin(v["cost"], v["acc"]) for k, v in ev["curves"].items()},
        "atBudgets": {k: [round(100 * a, 2) for a in v["acc_at_budgets"]] for k, v in ev["curves"].items()},
        "budgets": ev["budgets"], "gaps": ev["gaps"], "at5": ev["at5"], "corr": ev["score_gain_correlation"],
        "oracle": [round(v * 10000) for v in ev.get("oracle", [])],
        "minutes": round(met["seconds_total"] / 60, 1), "params": cfg["params"],
    }


def main():
    cfg = load("tree", "config.json")
    data = {"nodeMacs": cfg["node_macs"], "main": tree_block("tree"), "noctx": tree_block("tree_noctx"),
            "attn": tree_block("tree_attn"), "mono": {}, "examples": load("tree_noctx", "tree_examples.json") or load("tree", "tree_examples.json") or []}
    for name in ("mono32", "mono16"):
        met, c = load(name, "metrics.json"), load(name, "config.json")
        if met and c:
            data["mono"][name] = {"acc": round(100 * met["test"]["acc"], 2), "macs": c["macs_full"],
                                  "nodes": round(c["macs_full"] / cfg["node_macs"], 2)}
    js = "var TREE = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";"
    page = ROOT / "viz" / "index.html"
    html = page.read_text(encoding="utf-8")
    pattern = re.compile(r"/\*TREE_DATA_START\*/.*?/\*TREE_DATA_END\*/", re.S)
    if not pattern.search(html):
        raise SystemExit("markers /*TREE_DATA_START*/ ... /*TREE_DATA_END*/ not found in viz/index.html")
    page.write_text(pattern.sub(lambda _: "/*TREE_DATA_START*/" + js + "/*TREE_DATA_END*/", html), encoding="utf-8")
    have = [k for k in ("main", "noctx", "attn") if data[k]] + list(data["mono"])
    print(f"inlined {len(js) / 1024:.0f} KB of tree results ({', '.join(have)}; {len(data['examples'])} examples) into viz/index.html")


if __name__ == "__main__":
    main()
