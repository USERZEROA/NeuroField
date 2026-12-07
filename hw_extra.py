"""Would a trivial output-range check catch the silent instances?  (report/tmlr_hw.md, follow-up check)

    python gpu_run.py --name hw_extra -- .venv/Scripts/python.exe hw_extra.py     # small, reads cached logits only

For every module, the bound is the largest |logit| it produced on the fault-free VALIDATION split
(logits_val.pt, bf16 compute, as cached by cache_logits.py). A silent instance counts as caught by the
output-range check if at least 1% of its test images have a largest |logit| above the bound (factor 1)
or above twice the bound (factor 2), the same 1% rule as the non-finite check.
Writes results/hw_extra.json.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import torch

CONDS = {"bf16": "bitflip_silent_test.pt", "fp32": "hw_silent_fp32.pt", "fp32_ranger": "hw_silent_fp32_ranger.pt",
         "fp16": "hw_silent_fp16.pt", "int8": "hw_silent_int8.pt"}


def main():
    out = {"per_cond": {}}
    rows = {c: [] for c in CONDS}
    for s in (0, 1, 2):
        run = Path(f"results/pilot_L20_s{s}")
        val = torch.load(run / "logits_val.pt", map_location="cpu", weights_only=True)["clean"].float()
        bound = val.abs().amax(dim=(0, 2))                                   # (8,)
        meta = {i["key"]: i["direction"] for i in json.loads((run / "bitflip.json").read_text(encoding="utf-8"))["instances"]}
        for cond, fname in CONDS.items():
            f = run / fname
            if not f.exists():
                continue
            silent = torch.load(f, map_location="cpu", weights_only=True)
            for key, z in silent.items():
                d = int(key.split("_")[-1]) if cond != "bf16" else meta[key]
                peak = z.float().abs().amax(-1)                               # (N,)
                rows[cond].append({"seed": s, "key": key, "bound": round(bound[d].item(), 2),
                                   "over1": (peak > bound[d]).float().mean().item(),
                                   "over2": (peak > 2 * bound[d]).float().mean().item(),
                                   "peak_median": round(peak.median().item(), 2)})
    for cond, r in rows.items():
        if not r:
            continue
        out["per_cond"][cond] = {"n": len(r), "caught_factor1": sum(x["over1"] >= 0.01 for x in r),
                                 "caught_factor2": sum(x["over2"] >= 0.01 for x in r),
                                 "median_share_over_bound": round(st.median(x["over1"] for x in r), 4),
                                 "median_peak_over_bound": round(st.median(x["peak_median"] / x["bound"] for x in r), 2)}
        e = out["per_cond"][cond]
        print(f"{cond:12s} silent {e['n']:4d}: caught by output-range check {e['caught_factor1']} (bound x1), {e['caught_factor2']} (bound x2); "
              f"median share of images above the bound {100 * e['median_share_over_bound']:.1f}%, median ratio of typical |logit| peak to bound {e['median_peak_over_bound']}")
    out["instances"] = rows
    Path("results/hw_extra.json").write_text(json.dumps(out), encoding="utf-8")
    print("wrote results/hw_extra.json")


if __name__ == "__main__":
    main()
